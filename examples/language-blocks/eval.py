"""Score a vla:controller on the block tasks.

Usage: uv run python examples/language-blocks/eval.py <address> <key-id> <key> --controller <name>
       --condition seen|wording|held_out|steer|steps [--blocks 1|2|3] [--self-driven] [--seeds 10000-10049]

Per seed: reset and lay out the blocks, start the controller, watch until success, the first mistake or the time
limit, stop. Appends to eval-<controller>-<condition>.jsonl next to this script; seeds already there without an
error are skipped, and three seeds with an error in a row stop the script. The address and keys can also come from
VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import traceback
from pathlib import Path

from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.services.generic import Generic as GenericService
from viam.services.motion import MotionClient

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b
import wordings

HERE = Path(__file__).parent
CONDITIONS = ("seen", "wording", "held_out", "steer", "steps")
LIMIT_PER_BLOCK_S = 30.0  # about twice the expert's time, counted from the controller running
READY_S = 180.0  # for the policy to load and, self-driven, write its first subtask
POLL_S = 0.1
REST_S = 1.0  # watched after the stop, for a released block to land
STEER_AT = 0.5  # steer once this fraction of the horizontal way to the first-named block is left
CLOSING_BELOW = 90.0  # percent open: under it the sim gripper takes a command as closing; fully open reads 99.7


class RunError(Exception):
    """The run says nothing about the policy: it is left out of the results and run again."""


def episode_spec(seed: int, condition: str, n_blocks: int | None) -> tuple[b.Order, str, str]:
    """(the order scored, its instruction, the instruction the run starts with). Only steer's and steps' differ."""
    orders = b.orders_for(condition, n_blocks)
    order = b.order_for(seed, orders)
    if condition == "wording":
        said = wordings.held_out_wordings(order)
        task = said[seed // len(orders) % len(said)]  # every order gets every wording
        return order, task, task
    task = b.task_text(order)
    if condition == "steps":
        return order, task, b.task_text(order[:1])
    if condition != "steer":
        return order, task, task
    others = [c for c in b.COLOURS if c != order[0]]
    return order, task, b.task_text((others[seed // len(orders) % len(others)],))


async def episode(robot, controller_name: str, seed: int, condition: str, n_blocks: int | None,
                  self_driven: bool, clock: b.Clock, args) -> dict:
    order, task, first = episode_spec(seed, condition, n_blocks)
    steer, steps = condition == "steer", condition == "steps"
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")
    controller = GenericService.from_robot(robot, controller_name)
    referee = b.Referee(order)
    tool = None  # mm, read when steering
    row = {"controller": controller_name, "condition": condition, "self_driven": self_driven, "blocks": len(order),
           "seed": seed, "order": list(order), "task": task, "success": False, "correct": 0, "ended": "error",
           "seconds": 0.0, "error": "", "last_error": "", "subtask_failures": 0,
           # the controller's own timing over the run; None: not reported
           "sequential_seen": None, "sequential_fraction": None, "starved_ticks": None}
    regimes: list[str] = []  # one per status poll while running
    if steer:
        row |= {"from_task": first, "steered": False, "picked": None}
        named = next(c for c in b.COLOURS if b.task_text((c,)) == first)
        block = b.layout(seed)[named][:2]
    else:
        row |= {"picks": [], "empty_closed_s": None}
    if steps:
        row["commands"] = []
    sent = 0  # steps: the index in order of the block last asked for
    landed: dict[str, float] = {}  # colour -> when it was first seen in the bin and let go, while it stays so
    empty_since = None  # the last reading's time, if the gripper was then closed on nothing
    running_at = None
    script = asyncio.current_task()

    async def stop_controller() -> None:
        try:
            await b.bounded(controller.do_command({"command": "stop"}))
        except Exception as e:  # still running: what happens next isn't this seed's outcome
            why = f"stop failed: {b.scrub(e, args)}"
            row["error"] = row["error"] or why
            if script.cancelling():  # no row will say so
                print(f"{why}. THE CONTROLLER MAY STILL BE DRIVING", flush=True)

    async def watch(driving: bool = False) -> bool:
        nonlocal tool, empty_since
        meta: dict = {}
        positions, holding = await b.bounded(b.look(world, gripper, meta))
        now = clock.monotonic()
        if steer:
            pose = (await b.bounded(motion.get_pose("pick-gripper", "world"))).pose
            tool = pose.x, pose.y, pose.z
        referee.see(positions, holding, tool)
        inside = set() if holding else b.binned(positions)
        for colour in b.COLOURS:
            if colour in inside:
                landed.setdefault(colour, now)
            else:
                landed.pop(colour, None)
        if not steer:
            since = round(now - running_at, 1) if running_at is not None else 0.0
            wanted = order[referee.score.correct] if referee.score.correct < len(order) else None  # next to go in
            row["picks"] += [{"colour": c, "seconds": since, "wanted": wanted}
                             for c in referee.lifts[len(row["picks"]):]]
            percent = b.opening(meta)
            if driving and percent is not None:
                empty = not holding and percent < CLOSING_BELOW
                # two readings in a row, as for scoring: the jaws pass through on the way to and from a block
                more = now - empty_since if empty and empty_since is not None else 0.0
                row["empty_closed_s"] = (row["empty_closed_s"] or 0.0) + more
                empty_since = now if empty else None
        return holding

    async def instruct(text: str) -> dict | None:
        """set_instruction. Refused because the run has just failed is the run's outcome: that status is returned."""
        try:
            await b.bounded(controller.do_command({"command": "set_instruction", "text": text}))
        except Exception:
            status = await b.bounded(controller.do_command({"command": "status"}))
            if status.get("state") != "error":
                raise
            return status
        return None

    try:
        await b.bounded(controller.do_command({"command": "stop"}))  # a run left over from a stopped script
        await b.bounded(motion.do_command({"teleop_stop": True}))
        home = await b.bounded(b.reset_scene(world, gripper, motion, seed, clock))
        start = {"command": "start", "task": first}
        if self_driven:
            start["self_driven"] = True
        began = clock.monotonic()
        await b.bounded(controller.do_command(start))
        while True:
            await clock.sleep(POLL_S)
            status = await b.bounded(controller.do_command({"command": "status"}))
            state = status.get("state")
            row["subtask_failures"] = status.get("subtask_failures", 0)
            row["last_error"] = b.scrub(status.get("last_error", ""), args)
            now = clock.monotonic()
            if running_at is None and state == "running":
                running_at = now
            if state == "running" and status.get("regime"):
                regimes.append(status["regime"])
            if running_at is not None and "starved_ticks" in status:  # start resets the count
                row["starved_ticks"] = int(status["starved_ticks"])
            holding = await watch(driving=running_at is not None)
            if steer and not row["steered"] and referee.picked is not None:
                # the named block is where the tool was bound, so only a missed poll gets here without steering;
                # any other block is the policy not doing what it was told
                if referee.picked == named:
                    raise RunError("the named block was lifted before the steering instruction could be sent")
                row["ended"] = "wrong_block_unsteered"
                break
            if (steer and not row["steered"] and state == "running" and not holding
                    and math.dist(tool[:2], block) < STEER_AT * math.dist((home.x, home.y), block)):
                if refused := await instruct(b.pick_text(order[0])):
                    state, row["last_error"] = "error", b.scrub(refused.get("last_error", ""), args)
                else:
                    row["steered"] = True
            # the next step, once the referee has the last one in the bin
            if (steps and state == "running" and not referee.score.failed
                    and sent < referee.score.correct < len(order)):
                text = b.task_text((order[referee.score.correct],))
                if refused := await instruct(text):
                    state, row["last_error"] = "error", b.scrub(refused.get("last_error", ""), args)
                else:
                    at = clock.monotonic()
                    row["commands"].append({"text": text, "seconds": round(at - running_at, 1),
                                            "since_landed_s": round(at - landed[order[referee.score.correct - 1]], 2)})
                    sent = referee.score.correct
            # steering is scored on the block lifted, everything else on the bin
            if steer and referee.picked is not None:
                row["ended"] = "success" if referee.picked == order[0] else "mistake"
            elif not steer and referee.score.success:
                row["ended"] = "success"
            elif not steer and referee.score.failed:
                row["ended"] = "mistake"
            elif state == "error":
                if running_at is not None:
                    row["ended"] = "controller_error"
                # a policy that wrote no first subtask failed the task; anything else never tested it
                elif ("first subtask prediction failed" in row["last_error"]
                      and b.empty_subtask(row["last_error"])):
                    row["ended"] = "no_subtask"
                else:
                    raise RunError(f"controller never ran: {row['last_error']}")
            elif state not in ("waiting_for_policy", "running"):
                raise RunError(f"the controller is {state}: something else stopped it")
            elif running_at is None and now - began > READY_S:
                raise RunError(f"the controller was not running after {READY_S:.0f} s")
            elif running_at is not None and now - running_at >= LIMIT_PER_BLOCK_S * len(order):
                row["ended"] = "timeout_unsteered" if steer and not row["steered"] else "timeout"
            else:
                continue
            break
    except RunError as e:
        row["error"] = str(e)
    except Exception as e:  # this seed's error; the next seed still runs
        row["error"] = b.scrub(e, args)
    finally:
        if running_at is not None:
            row["seconds"] = round(clock.monotonic() - running_at, 1)
        await b.finish(stop_controller())
    if not row["error"]:
        try:  # the final bin is what counts: a block seen falling in can still bounce out
            for _ in range(round(REST_S / POLL_S)):
                await clock.sleep(POLL_S)
                await watch()
        except Exception as e:
            row["error"], row["ended"] = b.scrub(e, args), "error"
    if regimes:
        row["sequential_seen"] = "sequential" in regimes
        row["sequential_fraction"] = round(regimes.count("sequential") / len(regimes), 3)
    if row.get("empty_closed_s") is not None:
        row["empty_closed_s"] = round(row["empty_closed_s"], 2)
    row["correct"] = referee.score.correct
    done = row["steered"] and referee.picked == order[0] if steer else referee.score.success
    row["success"] = not row["error"] and done
    if row["success"]:  # it can land after the limit, while the arm is stopping
        row["ended"] = "success"
    elif row["ended"] == "success":  # seen done, and no longer after the rest
        row["ended"] = "mistake" if referee.score.failed else "bounced_out"
    if steer:
        row["picked"] = referee.picked
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b.add_connection_args(p)
    p.add_argument("--controller", required=True)
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--blocks", type=int, choices=[1, 2, 3])
    p.add_argument("--self-driven", action="store_true", help="the task is the goal; the policy writes the steps")
    p.add_argument("--seeds", default=b.EVAL_SEEDS)
    a = p.parse_args(argv)
    b.check_connection_args(p, a)
    if a.condition == "steps" and a.self_driven:
        p.error("steps can't be --self-driven: its set_instruction would stop the policy writing its own subtasks")
    try:
        b.orders_for(a.condition, a.blocks)
    except ValueError as e:
        p.error(str(e))
    return a


async def run(robot, args: argparse.Namespace, out_dir: Path, clock: b.Clock) -> None:
    out = out_dir / f"eval-{args.controller}-{args.condition}.jsonl"
    done = {(r["seed"], r["task"], r["self_driven"]) for r in b.read_rows(out) if not r["error"]}
    seeds = b.seeds(args.seeds)
    todo = [s for s in seeds
            if (s, episode_spec(s, args.condition, args.blocks)[1], args.self_driven) not in done]
    if len(todo) < len(seeds):
        print(f"{len(seeds) - len(todo)} seed(s) already in {out.name}, not run again: move the file away to "
              "measure a retrained model", flush=True)
    wins = errors = in_a_row = 0
    for n, seed in enumerate(todo, 1):
        b.stop_if_cancelled()
        row = await episode(robot, args.controller, seed, args.condition, args.blocks, args.self_driven, clock, args)
        b.stop_if_cancelled()
        b.append_row(out, row)
        wins, errors = wins + row["success"], errors + bool(row["error"])
        print(f"seed {seed}: {'ok' if row['success'] else 'FAIL'} {row['ended']} {row['correct']}/{row['blocks']} "
              f"{row['seconds']} s {row['error']}", flush=True)
        in_a_row = in_a_row + 1 if row["error"] else 0
        if in_a_row == b.FAILURES_IN_A_ROW:
            sys.exit(f"stopped after {n} of {len(todo)} seed(s): {in_a_row} seeds in a row had an error. Fix it and "
                     f"run the same command again; finished seeds are skipped. Last: {row['error']}")
    print(f"{args.controller} {args.condition}, this run: {wins}/{len(todo) - errors}, {errors} error(s) to rerun. "
          f"Totals: report.py {out}")


async def main() -> None:
    args = parse_args()
    signalled = b.cancel_on_signals()
    robot = await b.connect(args)
    try:
        await run(robot, args, HERE, b.Clock())
    except asyncio.CancelledError:
        if not signalled:
            raise
        sys.exit(f"stopped by {signalled[0]}")
    except Exception:
        sys.exit(b.scrub(traceback.format_exc(), args))
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
