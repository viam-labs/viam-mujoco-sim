"""Records the steerable scene's demos: streams the UR5e through the motion service's teleop from
steer.episode_plan(), one episode per seed, with capture control, and writes down when each command applied.

Usage: uv run python examples/language-blocks/steer_expert.py <address> <key-id> <key> --seeds 20000-20119
       [--dry-run]

Run it on the machine that runs viam-server, as expert.py, with the machine from steerable-blocks.json. Seeds:
sort 20000-20119, branch 21000-21159, switch 22000-22059, recover 23000-23059; to rehearse, 24000-24004,
24010-24015, 24020-24024 and 24030-24033.

Episodes append to steer-episodes.jsonl next to this script; --dry-run records nothing and writes to
steer-dry.jsonl. A seed whose run fails (an RPC error or timeout) is not written, and one where a command didn't
end as it should is written with "success": false: run the command again for them. Three errors, or five such
episodes (not counting seeds that had failed before), in a row stop the script."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import sys
import traceback
import uuid
from pathlib import Path

from google.protobuf import json_format
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.proto.common import PoseInFrame
from viam.proto.service.motion import MoveRequest
from viam.services.motion import MotionClient

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b
import steer
from expert import CAPTURE_WARNING, FPS, TAIL_TICKS, Capture, go_to_start, stream, tick_wait

HERE = Path(__file__).parent
CARRY_MM = b.APPROACH_MM[1]  # set_up's sideways moves: over every block and rim, held block and all
DROP_MM = 40.0  # a binned block is let fall this far: set down at table height it is inside the bin's floor
# how far from where it was asked to be set_up lets the tool or a block be
AT_MM = 10.0
HELD_MM = 60.0  # of the tool point: a block this close is in the jaws
# the start, still, between starting capture and tick 0: the first frame comes 0.1 to 0.2 s after the start, and
# must show the state the first command is given in, not jaws already moving
LEAD_TICKS = 3
UNDONE_IN_A_ROW = 5  # episodes with a command not done: more means something is wrong, not the seeds


async def tool_at(motion) -> b.Point:
    pose = (await motion.get_pose("pick-gripper", "world")).pose
    return pose.x, pose.y, pose.z


async def look(world, gripper) -> tuple[dict[str, list[float]], bool, float | None]:
    """(every prop's position in metres, whether the gripper holds something, the jaws' opening 0 to 100)."""
    replies = await asyncio.gather(
        *(world.do_command({"command": "get_prop_pose", "prop": n}) for n in steer.NAMES))
    status = await gripper.is_holding_something()  # after the positions, as b.look
    return ({n: list(r["pose"]["position"]) for n, r in zip(steer.NAMES, replies)}, status.is_holding_something,
            b.opening(status.meta))


async def drive(motion, track: b.Track, clock: b.Clock) -> None:
    """Streams a track that starts where the arm is."""
    due = clock.monotonic()
    for tick in range(round(track.t * FPS) + 1):
        await b.bounded(stream(motion, *track.sample(tick / FPS)[:2]))
        due = await tick_wait(due, clock)


async def home_pose(robot, clock: b.Clock):
    """Reset the world and open the gripper; returns the gripper's pose there, at home."""
    motion = MotionClient.from_robot(robot, "builtin")
    await b.bounded(motion.do_command({"teleop_stop": True}))  # a pipeline left by a stopped run
    await b.bounded(Generic.from_robot(robot, "sim-world").do_command({"command": "reset"}))
    await b.bounded(Gripper.from_robot(robot, "pick-gripper").open())
    await clock.sleep(b.RESET_S)
    return (await b.bounded(motion.get_pose("pick-gripper", "world"))).pose


async def _teleop_start(motion, pose) -> None:
    req = MoveRequest(name="builtin", component_name="pick-gripper",
                      destination=PoseInFrame(reference_frame="world", pose=pose))
    await b.bounded(motion.do_command({"teleop_start": json_format.MessageToJson(req)}))


async def _place(world, name: str, place: tuple[float, float, float], yaw: float) -> None:
    half = math.radians(yaw) / 2
    await b.bounded(world.do_command({"command": "set_prop_pose", "prop": name,
                                      "position": [v / 1000 for v in place],
                                      "orientation_wxyz": [math.cos(half), 0.0, 0.0, math.sin(half)]}))


async def _take(robot, state: steer.State, home: b.Point, clock: b.Clock) -> tuple[b.Point, float]:
    """Grasps the held block where it was picked up, as the plans do, and lifts it; returns where the arm is."""
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")
    x, y, yaw = state.blocks[state.held]
    above, grasp = (x, y, CARRY_MM), (x, y, b.GRASP_Z_MM)
    await go_to_start(motion, home, b.Track([(0.0, above, yaw, b.OPEN)]), clock)
    for left in (1, 0):
        down = b.Track([(0.0, above, yaw, b.OPEN)])
        down.move(grasp, yaw, b.DOWN_MM_S)
        down.hold(b.SETTLE_S)
        await drive(motion, down, clock)
        await b.bounded(gripper.grab())
        up = b.Track([(0.0, grasp, yaw, b.CLOSED)])
        up.hold(b.JAWS_S)
        await drive(motion, up, clock)  # held there while the jaws close, as the plans do
        holding = (await b.bounded(gripper.is_holding_something())).is_holding_something
        if not holding:
            await b.bounded(gripper.open())
            await clock.sleep(b.JAWS_S)
        up = b.Track([(0.0, grasp, yaw, b.CLOSED)])
        up.move(above, yaw, b.DOWN_MM_S)
        await drive(motion, up, clock)
        if holding:
            return above, yaw
        if left:  # the miss may have shoved it
            await _place(world, state.held, (x, y, b.PLACE_Z_MM), yaw)
            await clock.sleep(b.SETTLE_SCENE_S)
    raise RuntimeError(f"set up: {state.held} was not grasped")


async def _check(robot, state: steer.State) -> None:
    motion = MotionClient.from_robot(robot, "builtin")
    tool = await b.bounded(tool_at(motion))
    positions, holding, opening = await b.bounded(
        look(Generic.from_robot(robot, "sim-world"), Gripper.from_robot(robot, "pick-gripper")))
    wrong = []
    if math.dist(tool, state.at) > AT_MM:
        wrong.append(f"the tool is {math.dist(tool, state.at):.0f} mm from the start")
    if holding != (state.held is not None):
        wrong.append("the gripper holds something" if holding else "the gripper holds nothing")
    elif not holding and (opening < 10) != (state.grip == b.CLOSED):
        wrong.append(f"the jaws are at {opening:.0f}")
    for name in steer.NAMES:
        at = [v * 1000 for v in positions[name]]
        if name == state.held:
            right = math.dist(at, tool) < HELD_MM
        elif name in state.blocks:
            right = math.dist(at[:2], state.blocks[name][:2]) <= AT_MM and at[2] <= b.LIFTED_MM
        else:
            right = math.dist(at, steer.PARKED[name]) <= 100
        if not right:
            wrong.append(f"{name} is at {[round(v) for v in at]}")
    if wrong:
        raise RuntimeError("set up: " + "; ".join(wrong))


async def set_up(robot, state: steer.State, clock: b.Clock) -> None:
    """Puts the scene in a start state, from a reset. The arm goes sideways at CARRY_MM or higher and comes
    straight down, turned already, so a low start can't sweep through blocks. Ends with teleop stopped."""
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")
    pose = await home_pose(robot, clock)
    home = (pose.x, pose.y, pose.z)
    for name in sorted(steer.NAMES, key=lambda n: n in state.blocks):  # the unused ones out of the way first
        if name in state.blocks:
            x, y, yaw = state.blocks[name]  # a held block's is where it is picked up from
            await _place(world, name, (x, y, b.PLACE_Z_MM + (DROP_MM if steer.bin_of((x, y)) else 0.0)), yaw)
        else:
            await _place(world, name, steer.PARKED[name], 0.0)
    await clock.sleep(b.SETTLE_SCENE_S)
    try:
        await _teleop_start(motion, pose)
        if state.grip == b.CLOSED and state.held is None:  # at home, far above every block
            await b.bounded(gripper.grab())
            await clock.sleep(b.JAWS_S)
        high = (*state.at[:2], max(CARRY_MM, state.at[2]))
        if state.held:
            at, yaw = await _take(robot, state, home, clock)
            over = b.Track([(0.0, at, yaw, state.grip)])
            over.move(high, state.yaw)
            await drive(motion, over, clock)
        else:
            await go_to_start(motion, home, b.Track([(0.0, high, state.yaw, state.grip)]), clock)
        down = b.Track([(0.0, high, state.yaw, state.grip)])
        down.move(state.at, state.yaw, b.DOWN_MM_S)
        down.hold(b.SETTLE_S)
        await drive(motion, down, clock)
        await _check(robot, state)
    finally:
        await b.finish(b.bounded(motion.do_command({"teleop_stop": True})))


def judge(span: steer.Span, positions: dict, holding: bool, opening: float, tool: b.Point,
          after: steer.State | None) -> bool:
    """Whether the scene is as the span should leave it. A held block is told by where it is: the gripper's
    reading can miss once. after: the state the next command is given in, which is what a cut-short span must
    have reached."""
    held = span.before.held

    def carried(name: str) -> bool:
        return math.dist([v * 1000 for v in positions[name]], tool) < HELD_MM

    if span.interrupted:
        if after.held:
            return carried(after.held)
        if held:  # the plan has put it down by the cut
            return steer.where(positions[held]) == (steer.bin_of(after.blocks[held]) or "table")
        position = positions[span.command.target]  # never picked up
        return steer.where(position) not in steer.BINS and position[2] * 1000 <= b.LIFTED_MM
    verb = span.command.verb
    if held and verb == "open":
        over = steer.bin_of(span.before.at)
        if over and steer.where(positions[held]) != over:
            return False
    elif held and verb not in ("pick up", "put", "close") and not carried(held):
        return False
    return steer.done(span.command, span.before, positions, holding, opening, tool)


async def episode(robot, seed: int, capture: bool, control: Capture, clock: b.Clock) -> dict:
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")

    await control.stop()  # left on by a run that was killed
    home = await home_pose(robot, clock)
    kind = steer.kind_of(seed)
    plan = steer.episode_plan(kind, seed, (home.x, home.y, home.z))
    await set_up(robot, plan.start, clock)
    track, task = plan.track, plan.task or steer.COMMAND_TASK
    tag = f"episode:{uuid.uuid4()}"
    last = round(track.t * FPS)
    # each span with the state the next one is given in, by the tick it ends on
    ends = {round(s.end_s * FPS): (s, z.before if z else None)
            for s, z in zip(plan.spans, [*plan.spans[1:], None])}
    sent: list[float] = []  # the wall time of each tick
    failed: list[str] = []
    _, at, yaw, grip = track.knots[0]
    try:
        await _teleop_start(motion, (await b.bounded(motion.get_pose("pick-gripper", "world"))).pose)
        still = b.Track([(0.0, at, yaw, grip)])
        still.hold(b.START_HOLD_S)
        await drive(motion, still, clock)  # at rest before capture
        start = clock.time()
        if capture:
            await control.start([f"cmd:{task}", f"seed:{seed}", tag])
        due = clock.monotonic()
        for _ in range(LEAD_TICKS):  # part of the first span, which starts at start
            await b.bounded(stream(motion, at, yaw))
            due = await tick_wait(due, clock)
        for tick in range(last + 1 + TAIL_TICKS):
            # before this tick's jaw command, which is the next command's and could undo this one's end
            if tick in ends:
                seen = await b.bounded(look(world, gripper))
                span, after = ends[tick]
                if not judge(span, *seen, await b.bounded(tool_at(motion)), after):
                    failed.append(span.text)
            point, turned, wanted = track.sample(tick / FPS)
            # a block that fell out over its bin looks, at the span's end, like one put there
            if wanted == b.OPEN != grip:
                span = next(s for s in plan.spans if round(s.start_s * FPS) <= tick < round(s.end_s * FPS))
                name = span.before.held or (span.command.target if span.command.verb == "put" else None)
                if name:
                    positions = (await b.bounded(look(world, gripper)))[0]
                    if math.dist([v * 1000 for v in positions[name]], await b.bounded(tool_at(motion))) >= HELD_MM:
                        failed.append(span.text)
            sent.append(clock.time())
            calls = [stream(motion, point, turned)]
            if wanted != grip:
                grip = wanted
                calls.append(gripper.open() if wanted == b.OPEN else gripper.grab())
            await b.bounded(asyncio.gather(*calls))
            due = await tick_wait(due, clock)
    finally:
        try:
            if capture:
                await control.stop()
            stop = clock.time()
        finally:
            await b.finish(b.bounded(motion.do_command({"teleop_stop": True})))

    def wall(t: float) -> float:
        i = round(t * FPS)
        return start if i == 0 else stop if i == last else sent[i]

    return {"controller": "expert", "kind": kind, "episode": tag if capture else None, "seed": seed,
            "plan_seed": seed, "task": task, "success": not failed,
            "error": "not done: " + "; ".join(dict.fromkeys(failed)) if failed else "",
            "seconds": round(stop - start, 1), "planned_s": track.t,
            "sequence_window": [start, stop] if capture else None,
            "spans": [{"kind": s.kind, "text": s.text, "start": wall(s.start_s), "end": wall(s.end_s)}
                      for s in plan.spans]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b.add_connection_args(p)
    p.add_argument("--seeds", required=True, help="one, or a range such as 20000-20119")
    p.add_argument("--dry-run", action="store_true", help="move and judge, but record nothing")
    a = p.parse_args(argv)
    b.check_connection_args(p, a)
    try:
        for seed in b.seeds(a.seeds):
            steer.kind_of(seed)
    except ValueError as e:
        p.error(str(e))
    return a


async def run(robot, args: argparse.Namespace, out_dir: Path, clock: b.Clock) -> None:
    control = Capture(robot, clock)
    try:
        await run_seeds(robot, args, out_dir, control, clock)
    finally:  # however the run ends
        if control.may_be_on:
            print(CAPTURE_WARNING, file=sys.stderr, flush=True)
    if control.may_be_on:
        sys.exit(1)


async def run_seeds(robot, args: argparse.Namespace, out_dir: Path, control: Capture, clock: b.Clock) -> None:
    capture = not args.dry_run
    out = out_dir / ("steer-episodes.jsonl" if capture else "steer-dry.jsonl")
    await control.stop()  # whatever the flags: a killed run can have left it on
    wins = n = failures = undone = 0
    errored: list[int] = []
    for seed in b.seeds(args.seeds):
        b.stop_if_cancelled()
        rows = b.read_rows(out)
        if capture and seed in b.latest_successes(rows):
            print(f"seed {seed}: already recorded, skipped", flush=True)
            continue
        try:
            row = await episode(robot, seed, capture, control, clock)
        except Exception as e:
            why, failures = b.scrub(e, args), failures + 1
            errored.append(seed)
            print(f"seed {seed}: ERROR, not recorded: {why}", flush=True)
            b.stop_if_cancelled()
            if failures < b.FAILURES_IN_A_ROW:
                continue
            with contextlib.suppress(Exception):  # run() warns if it stays on
                await control.stop()
            sys.exit(f"stopped: {failures} seeds in a row failed. Fix it and run the same command again. Last: {why}")
        b.stop_if_cancelled()
        failures = 0
        b.append_row(out, row)
        wins, n = wins + row["success"], n + 1
        print(f"seed {seed}: {'ok' if row['success'] else 'FAIL ' + row['error']} ({row['seconds']} s)", flush=True)
        # one that failed before is left out of the count: a rerun skips the successes between such seeds, and
        # would stop at the same ones every time
        if row["success"]:
            undone = 0
        elif not any(r["seed"] == seed and not r["success"] for r in rows):
            undone += 1
        if undone == UNDONE_IN_A_ROW:
            sys.exit(f"stopped: {undone} episodes in a row were not done. Look at why, then run the same command "
                     f"again. Last: {row['error']}")
    print(f"expert: {wins}/{n}")
    if errored:
        print(f"not recorded: {', '.join(map(str, errored))}. Run the same command again for them.")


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
