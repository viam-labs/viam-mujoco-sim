"""Score a vla:controller on the block tasks.

Usage: uv run python examples/language-blocks/eval.py <address> <key-id> <key> --controller <name>
       --condition seen|wording|held_out|steer [--blocks 1|2|3] [--self-driven] [--seeds 10000-10049]

Per seed: reset and lay out the blocks, start the controller, watch the bin until success, the first mistake or
the time limit, stop. Appends to eval-<controller>-<condition>.jsonl next to this script; seeds already there
without an error are skipped. The address and keys can also come from VIAM_ADDRESS, VIAM_API_KEY_ID and
VIAM_API_KEY."""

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
CONDITIONS = ("seen", "wording", "held_out", "steer")
LIMIT_PER_BLOCK_S = 30.0  # about twice the expert's time, counted from the controller running
READY_S = 180.0  # for the policy to load and, self-driven, write its first subtask
POLL_S = 0.1
RPC_S = 10.0  # a hung call fails the seed instead of the whole run
REST_S = 1.0  # watched after the stop, for a released block to land
STEER_AFTER_MM = 20.0  # the tool this far from home: the run is under way


class RunError(Exception):
    """The run says nothing about the policy: it is left out of the results and run again."""


def episode_spec(seed: int, condition: str, n_blocks: int | None) -> tuple[b.Order, str, str]:
    """(the order scored, its instruction, the instruction the run starts with). Only steer's differ."""
    orders = b.orders_for(condition, n_blocks)
    order = b.order_for(seed, orders)
    if condition == "wording":
        said = wordings.held_out_wordings(order)
        task = said[seed // len(orders) % len(said)]  # every order gets every wording
        return order, task, task
    task = b.task_text(order)
    if condition != "steer":
        return order, task, task
    others = [c for c in b.COLOURS if c != order[0]]
    return order, task, b.task_text((others[seed // len(orders) % len(others)],))


async def bounded(call):
    return await asyncio.wait_for(call, RPC_S)


async def episode(robot, controller_name: str, seed: int, condition: str, n_blocks: int | None,
                  self_driven: bool, clock: b.Clock, args) -> dict:
    order, task, first = episode_spec(seed, condition, n_blocks)
    steer = condition == "steer"
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")
    controller = GenericService.from_robot(robot, controller_name)
    referee = b.Referee(order)
    row = {"controller": controller_name, "condition": condition, "self_driven": self_driven, "blocks": len(order),
           "seed": seed, "order": list(order), "task": task, "success": False, "correct": 0, "ended": "error",
           "seconds": 0.0, "error": "", "last_error": "", "subtask_failures": 0}
    if steer:
        row |= {"from_task": first, "steered": False, "picked": None}
    running_at = None

    async def watch() -> bool:
        positions, holding = await bounded(b.look(world, gripper))
        referee.see(positions, holding)
        return holding

    try:
        await bounded(controller.do_command({"command": "stop"}))  # a run left over from a stopped script
        await bounded(motion.do_command({"teleop_stop": True}))
        home = await bounded(b.reset_scene(world, gripper, motion, seed, clock))
        start = {"command": "start", "task": first}
        if self_driven:
            start["self_driven"] = True
        began = clock.monotonic()
        await bounded(controller.do_command(start))
        while True:
            await clock.sleep(POLL_S)
            status = await bounded(controller.do_command({"command": "status"}))
            state = status.get("state")
            row["subtask_failures"] = status.get("subtask_failures", 0)
            row["last_error"] = b.scrub(status.get("last_error", ""), args)
            now = clock.monotonic()
            if running_at is None and state == "running":
                running_at = now
            holding = await watch()
            if steer and not row["steered"] and state == "running":
                if holding:
                    raise RunError("the gripper held a block before the steering instruction")
                tool = (await bounded(motion.get_pose("pick-gripper", "world"))).pose
                if math.dist((tool.x, tool.y, tool.z), (home.x, home.y, home.z)) > STEER_AFTER_MM:
                    await bounded(controller.do_command({"command": "set_instruction", "text": task}))
                    row["steered"] = True
            if referee.score.success:
                row["ended"] = "success"
            elif referee.score.failed:
                row["ended"] = "mistake"
            elif state == "error":
                if running_at is None:
                    raise RunError(f"controller never ran: {row['last_error']}")
                row["ended"] = "controller_error"
            elif state not in ("waiting_for_policy", "running"):
                raise RunError(f"the controller is {state}: something else stopped it")
            elif running_at is None and now - began > READY_S:
                raise RunError(f"the controller was not running after {READY_S:.0f} s")
            elif running_at is not None and now - running_at >= LIMIT_PER_BLOCK_S * len(order):
                row["ended"] = "timeout"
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
        try:
            await bounded(controller.do_command({"command": "stop"}))
        except Exception as e:  # still running: what happens next isn't this seed's outcome
            row["error"] = row["error"] or f"stop failed: {b.scrub(e, args)}"
    if not row["error"]:
        try:  # the final bin is what counts: a block seen falling in can still bounce out
            for _ in range(round(REST_S / POLL_S)):
                await clock.sleep(POLL_S)
                await watch()
        except Exception as e:
            row["error"], row["ended"] = b.scrub(e, args), "error"
    row["correct"] = referee.score.correct
    row["success"] = not row["error"] and referee.score.success and (not steer or row["steered"])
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
    wins = errors = 0
    for seed in todo:
        row = await episode(robot, args.controller, seed, args.condition, args.blocks, args.self_driven, clock, args)
        b.append_row(out, row)
        wins, errors = wins + row["success"], errors + bool(row["error"])
        print(f"seed {seed}: {'ok' if row['success'] else 'FAIL'} {row['ended']} {row['correct']}/{row['blocks']} "
              f"{row['seconds']} s {row['error']}", flush=True)
    print(f"{args.controller} {args.condition}, this run: {wins}/{len(todo) - errors}, {errors} error(s) to rerun. "
          f"Totals: report.py {out}")


async def main() -> None:
    args = parse_args()
    robot = await b.connect(args)
    try:
        await run(robot, args, HERE, b.Clock())
    except Exception:
        sys.exit(b.scrub(traceback.format_exc(), args))
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
