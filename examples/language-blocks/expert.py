"""Scripted expert for the block tasks: streams the UR5e through the motion service's teleop from blocks.plan(),
one episode per seed, records each with capture control and writes down when each label applied.

Usage: uv run python examples/language-blocks/expert.py <address> <key-id> <key> --seeds 0-599 [--per-order 28]
       [--no-capture] [--condition seen|held_out] [--blocks 1|2|3] [--probe <policy>]

Run it on the machine that runs viam-server: the labels are timed by this process's clock and the frames by
viam-server's. The address and keys can also come from VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY.

Captured runs append to episodes.jsonl, --no-capture runs (the ceiling) to ceiling.jsonl and --probe runs to
probe.jsonl, all next to this script. A seed whose run fails (an RPC error or timeout) is not written: run the
command again for it. Three in a row stop the script.

The probe's share is over every seed in probe.jsonl for that policy and condition where the expert succeeded: a
failed episode's labels don't describe what the cameras saw."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import sys
import traceback
import uuid
from pathlib import Path

import numpy as np
from google.protobuf import json_format
from PIL import Image
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.components.sensor import Sensor
from viam.media.utils.pil import viam_to_pil_image
from viam.proto.common import Pose, PoseInFrame
from viam.proto.service.motion import MoveRequest
from viam.services.generic import Generic as GenericService
from viam.services.motion import MotionClient

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b

HERE = Path(__file__).parent
FPS = 10
TAIL_TICKS = 5  # held still and still recorded, so the last span has frames
REST_S = 1.0  # watched after the arm stops, for the last block to land


def bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """vla:controller's resample (its _bilinear_no_antialias): torch's bilinear, not PIL's, which low-pass
    filters first."""

    def coords(n_out: int, n_in: int) -> np.ndarray:
        return np.clip((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0.0, None)

    in_h, in_w = arr.shape[:2]
    y, x = coords(out_h, in_h), coords(out_w, in_w)
    y0, x0 = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    y1, x1 = np.minimum(y0 + 1, in_h - 1), np.minimum(x0 + 1, in_w - 1)
    wy, wx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    src = arr.astype(np.float32)
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bottom = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return np.clip(np.rint(top * (1.0 - wy) + bottom * wy), 0, 255).astype(np.uint8)


def resize_with_pad(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    """vla:controller's "pad" fit: keep the aspect ratio, black on the left and top."""
    h, w = arr.shape[:2]
    if (h, w) == (height, width):
        return arr
    ratio = max(w / width, h / height)
    new_h, new_w = max(1, int(h / ratio)), max(1, int(w / ratio))
    out = np.zeros((height, width, arr.shape[2]), dtype=np.uint8)
    out[height - new_h:, width - new_w:] = bilinear(arr, new_h, new_w)
    return out


CAPTURE_WARNING = "CAPTURE MAY STILL BE ON: stop it by running this again once the machine answers"


class Capture:
    """capture-control, remembering whether capture may have been left on."""

    def __init__(self, robot, clock: b.Clock) -> None:
        self.sensor, self.clock = Sensor.from_robot(robot, "capture-control"), clock
        self.may_be_on = False

    async def start(self, tags: list[str]) -> None:
        self.may_be_on = True
        await b.bounded(self.sensor.do_command({"start_capture": True, "frequency_hz": FPS, "tags": tags}))

    async def stop(self) -> None:
        """Tried again on a failure: capture left on records until something else stops it."""

        async def tries() -> None:
            self.may_be_on = True  # until one gets through
            for left in (2, 1, 0):
                try:
                    await b.bounded(self.sensor.do_command({"stop_capture": True}))
                    self.may_be_on = False
                    return
                except Exception:
                    if not left:
                        raise
                    await self.clock.sleep(1.0)

        await b.finish(tries())


async def start_probe(robot, name: str):
    """A function that asks the policy for its next subtask from the live cameras and state."""
    policy = GenericService.from_robot(robot, name)
    specs = await b.bounded(policy.do_command({"command": "specs"}))
    arm = Arm.from_robot(robot, "pick-arm")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    views = {}  # feature key -> (camera, the (height, width) the controller would send)
    for key in specs["image_feature_keys"]:
        camera = key.removeprefix("observation.images.").replace("_", "-")
        size = specs.get("preprocess_image_size") or specs["input_features"][key][1:]
        views[key] = Camera.from_robot(robot, camera), [int(v) for v in size]

    async def picture(camera, size) -> dict:
        image = viam_to_pil_image((await camera.get_images())[0][0]).convert("RGB")
        height, width = size
        data = io.BytesIO()
        fitted = resize_with_pad(np.asarray(image, dtype=np.uint8), height, width)
        Image.fromarray(fitted).save(data, format="JPEG", quality=90)
        return {"encoding": "jpeg", "data": base64.b64encode(data.getvalue()).decode("ascii"),
                "height": height, "width": width, "channels": 3}

    async def ask(goal: str) -> str:
        pictures = await asyncio.gather(*(picture(*view) for view in views.values()))
        joints = list((await arm.get_joint_positions()).values)
        opening = (await gripper.do_command({"get": True}))["position"]
        closure = min(max((b.OPEN - opening) / (b.OPEN - b.CLOSED), 0.0), 1.0)  # 0 = open, as trained
        reply = await policy.do_command({"command": "next_subtask", "images": dict(zip(views, pictures)),
                                         "state": {"values": [*joints, closure]}, "goal": goal})
        return reply["text"]

    return ask


async def probe_sample(ask, args, goal: str, t: float, label: str, samples: list[dict]) -> None:
    try:
        said = await asyncio.wait_for(ask(goal), 30.0)
    except Exception as e:
        if not b.empty_subtask(str(e)):  # a lost sample is noted, not fatal
            samples.append({"t": t, "label": label, "error": b.scrub(e, args)})
            return
        said = ""  # the policy's own answer: a miss
    samples.append({"t": t, "label": label, "said": said,
                    "match": said.strip().rstrip(".").lower() == label})


async def tick_wait(due: float, clock: b.Clock) -> float:
    """Sleeps until the tick after due, and says when that is. A late tick delays the rest; catching up in a
    burst would squeeze the motion and its labels."""
    due = max(due + 1 / FPS, clock.monotonic())
    await clock.sleep(due - clock.monotonic())
    return due


def stream(motion, point: b.Point, yaw: float):
    """The teleop call that sends the gripper to point, pointing down at yaw."""
    x, y, z = point
    pose = Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=(180 - yaw) % 360)
    return motion.do_command({"teleop_move": json_format.MessageToJson(
        PoseInFrame(reference_frame="world", pose=pose)), "component_name": "pick-gripper"})


async def go_to_start(motion, home: b.Point, track: b.Track, clock: b.Clock) -> None:
    """Straight from home to the track's first knot over teleop, then held there."""
    _, point, yaw, grip = track.knots[0]
    there = b.Track([(0.0, home, b.HOME_YAW_DEG, grip)])
    there.move(point, yaw)
    there.hold(b.START_HOLD_S)
    due = clock.monotonic()
    for tick in range(round(there.t * FPS) + 1):
        await b.bounded(stream(motion, *there.sample(tick / FPS)[:2]))
        due = await tick_wait(due, clock)


async def episode(robot, args, seed: int, order: b.Order, capture: bool, control: Capture, clock: b.Clock,
                  ask=None) -> dict:
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")

    await control.stop()  # left on by a run that was killed
    await b.bounded(motion.do_command({"teleop_stop": True}))  # a pipeline left by a stopped run
    home = await b.bounded(b.reset_scene(world, gripper, motion, seed, clock))
    at_home = (home.x, home.y, home.z)
    # only demos are varied: the ceiling and the probe measure the plain plan
    track, spans = b.plan(order, seed, at_home, varied=capture)
    task, tag = b.task_text(order), f"episode:{uuid.uuid4()}"
    referee = b.Referee(order)
    last = round(track.t * FPS)
    subtasks = [s for s in spans if s.kind == "subtask"]
    sent: list[float] = []  # the wall time of each tick
    samples: list[dict] = []
    asking = None
    grip = track.knots[0][3]
    try:
        req = MoveRequest(name="builtin", component_name="pick-gripper",
                          destination=PoseInFrame(reference_frame="world", pose=home))
        await b.bounded(motion.do_command({"teleop_start": json_format.MessageToJson(req)}))
        if capture:  # not recorded, nor in the episode's times
            await go_to_start(motion, at_home, track, clock)
        start = clock.time()
        if capture:
            await control.start([f"cmd:{task}", f"seed:{seed}", tag])
        due = clock.monotonic()
        for tick in range(last + 1 + TAIL_TICKS):
            point, yaw, wanted = track.sample(tick / FPS)
            sent.append(clock.time())
            calls = [stream(motion, point, yaw)]
            if wanted != grip:
                grip = wanted
                calls.append(gripper.open() if wanted == b.OPEN else gripper.grab())
            await b.bounded(asyncio.gather(*calls))
            referee.see(*await b.bounded(b.look(world, gripper)))
            # once a second, beside the ticks; a slow policy gets fewer samples, not a slower arm
            if ask and tick <= last and tick % FPS == 0 and (asking is None or asking.done()):
                t = tick / FPS
                label = next((s.text for s in subtasks if s.start_s <= t < s.end_s), subtasks[-1].text)
                asking = asyncio.create_task(probe_sample(ask, args, task, t, label, samples))
            due = await tick_wait(due, clock)
    except BaseException:
        if asking:
            asking.cancel()
        raise
    finally:
        try:
            if capture:
                await control.stop()
            stop = clock.time()
        finally:
            await b.finish(b.bounded(motion.do_command({"teleop_stop": True})))
    if asking:
        await asking
    for _ in range(round(REST_S * FPS)):
        await clock.sleep(1 / FPS)
        referee.see(*await b.bounded(b.look(world, gripper)))

    def wall(t: float) -> float:
        i = round(t * FPS)
        return start if i == 0 else stop if i == last else sent[i]

    row = {"controller": "expert", "condition": args.condition, "self_driven": False, "blocks": len(order),
           "episode": tag if capture else None, "seed": seed, "varied": capture, "order": list(order), "task": task,
           "success": referee.score.success, "correct": referee.score.correct, "error": "",
           "seconds": round(stop - start, 1), "planned_s": track.t,
           "sequence_window": [start, stop] if capture else None,
           "spans": [{"kind": s.kind, "text": s.text, "start": wall(s.start_s), "end": wall(s.end_s)}
                     for s in spans]}
    if capture:
        row["bumps"] = [[wall(start_s), wall(end_s)] for start_s, end_s in track.bumps]
    if ask:
        row |= {"policy": args.probe, "samples": samples}
    return row


def probe_score(rows: list[dict], policy: str, condition: str) -> str:
    mine = [r for r in rows if (r["policy"], r["condition"]) == (policy, condition)]
    samples = [s for r in mine if r["success"] for s in r["samples"]]
    matches = [s["match"] for s in samples if "match" in s]
    return (f"{policy}: {sum(matches)}/{len(matches)} subtasks matched the label; "
            f"{len(samples) - len(matches)} sample(s) lost to other errors; "
            f"{sum(not r['success'] for r in mine)} seed(s) left out where the expert failed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b.add_connection_args(p)
    p.add_argument("--seeds", required=True, help="one, or a range such as 0-599")
    p.add_argument("--no-capture", action="store_true")
    p.add_argument("--condition", default="seen", choices=["seen", "held_out"])
    p.add_argument("--blocks", type=int, choices=[1, 2, 3])
    p.add_argument("--per-order", type=int, help="stop recording an order once it has this many successes")
    p.add_argument("--probe", metavar="POLICY", help="no capture; ask this vla:policy for its subtasks")
    a = p.parse_args(argv)
    b.check_connection_args(p, a)
    try:
        b.orders_for(a.condition, a.blocks)
    except ValueError as e:
        p.error(str(e))
    if not (a.no_capture or a.probe):
        if a.condition == "held_out":
            p.error("held-out orders are never demonstrated: add --no-capture")
        for name, reserved in (("probe", b.PROBE_SEEDS), ("baseline", b.BASELINE_SEEDS), ("eval", b.EVAL_SEEDS)):
            if set(b.seeds(a.seeds)) & set(b.seeds(reserved)):
                p.error(f"--seeds overlaps the {name} seeds {reserved}: demos there would leak into training")
    elif a.per_order is not None:
        p.error("--per-order counts recorded demos: it needs capture")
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
    capture = not (args.no_capture or args.probe)
    out = out_dir / ("probe.jsonl" if args.probe else "ceiling.jsonl" if args.no_capture else "episodes.jsonl")
    orders = b.orders_for(args.condition, args.blocks)
    await control.stop()  # whatever the flags: a killed run can have left it on
    if capture and any(r["success"] and r.get("varied") is not True for r in b.read_rows(out)):
        sys.exit(f"{out} has demos recorded without the variation (no \"varied\": true): move it away first")
    ask = await start_probe(robot, args.probe) if args.probe else None
    wins = n = failures = 0
    failed: list[int] = []
    for seed in b.seeds(args.seeds):
        b.stop_if_cancelled()
        order = b.order_for(seed, orders)
        rows = b.read_rows(out)
        if capture:
            done = b.latest_successes(rows)
            if seed in done:  # recording it again would replace that episode
                print(f"seed {seed}: already recorded, skipped", flush=True)
                continue
            if args.per_order is not None and sum(tuple(r["order"]) == order for r in done.values()) >= args.per_order:
                continue
        elif args.probe:
            if any((r["policy"], r["condition"], r["seed"]) == (args.probe, args.condition, seed) for r in rows):
                print(f"seed {seed}: already probed, skipped (move probe.jsonl away for a retrained model)",
                      flush=True)
                continue
        elif args.no_capture and any(
                (r["seed"], r["condition"], r["task"]) == (seed, args.condition, b.task_text(order)) for r in rows):
            print(f"seed {seed}: already measured, skipped", flush=True)  # a failure too: no second chances
            continue
        try:
            row = await episode(robot, args, seed, order, capture, control, clock, ask)
        except Exception as e:
            why, failures = b.scrub(e, args), failures + 1
            failed.append(seed)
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
        print(f"seed {seed}: {'ok' if row['success'] else 'FAIL'} {' '.join(order)} ({row['seconds']} s)", flush=True)
    print(f"expert: {wins}/{n}")
    if failed:
        print(f"not recorded: {', '.join(map(str, failed))}. Run the same command again for them.")
    if args.per_order is not None:
        done = b.latest_successes(b.read_rows(out)).values()
        print("recorded per order: " + ", ".join(
            f"{' '.join(o)} {sum(tuple(r['order']) == o for r in done)}" for o in orders))
    if args.probe:
        print(probe_score(b.read_rows(out), args.probe, args.condition))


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
