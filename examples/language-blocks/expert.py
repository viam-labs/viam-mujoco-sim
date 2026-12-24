"""Scripted expert for the block tasks: streams the UR5e through the motion service's teleop from blocks.plan(),
one episode per seed, records each with capture control and writes down when each label applied.

Usage: uv run python examples/language-blocks/expert.py <address> <key-id> <key> --seeds 0-599 [--per-order 28]
       [--no-capture] [--condition seen|held_out] [--blocks 1|2|3] [--probe <policy>]

Run it on the machine that runs viam-server: the labels are timed by this process's clock and the frames by
viam-server's. The address and keys can also come from VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY.

Captured runs append to episodes.jsonl, --no-capture runs (the ceiling) to ceiling.jsonl and --probe runs to
probe.jsonl, all next to this script."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import sys
import traceback
import uuid
from pathlib import Path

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


async def start_probe(robot, name: str):
    """A function that asks the policy for its next subtask from the live cameras and state."""
    policy = GenericService.from_robot(robot, name)
    specs = await policy.do_command({"command": "specs"})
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
        # the controller's "pad" fit: keep the aspect ratio, black on the left and top
        ratio = max(image.width / width, image.height / height)
        scaled = image.resize((round(image.width / ratio), round(image.height / ratio)), Image.BILINEAR)
        out = Image.new("RGB", (width, height))
        out.paste(scaled, (width - scaled.width, height - scaled.height))
        data = io.BytesIO()
        out.save(data, format="JPEG", quality=90)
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
    except Exception as e:  # a lost sample is noted, not fatal
        samples.append({"t": t, "label": label, "error": b.scrub(e, args)})
        return
    samples.append({"t": t, "label": label, "said": said,
                    "match": said.strip().rstrip(".").lower() == label})


async def episode(robot, args, seed: int, order: b.Order, capture: bool, clock: b.Clock, ask=None) -> dict:
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")
    sensor = Sensor.from_robot(robot, "capture-control")

    await motion.do_command({"teleop_stop": True})  # a pipeline left by a stopped run
    home = await b.reset_scene(world, gripper, motion, seed, clock)
    track, spans = b.plan(order, seed, (home.x, home.y, home.z))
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
        await motion.do_command({"teleop_start": json_format.MessageToJson(req)})
        start = clock.time()
        if capture:
            await sensor.do_command({"start_capture": True, "frequency_hz": FPS,
                                     "tags": [f"cmd:{task}", f"seed:{seed}", tag]})
        due = clock.monotonic()
        for tick in range(last + 1 + TAIL_TICKS):
            (x, y, z), yaw, wanted = track.sample(tick / FPS)
            pose = Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=(180 - yaw) % 360)
            sent.append(clock.time())
            calls = [motion.do_command({"teleop_move": json_format.MessageToJson(
                PoseInFrame(reference_frame="world", pose=pose)), "component_name": "pick-gripper"})]
            if wanted != grip:
                grip = wanted
                calls.append(gripper.open() if wanted == b.OPEN else gripper.grab())
            await asyncio.gather(*calls)
            referee.see(*await b.look(world, gripper))
            # once a second, beside the ticks; a slow policy gets fewer samples, not a slower arm
            if ask and tick <= last and tick % FPS == 0 and (asking is None or asking.done()):
                t = tick / FPS
                label = next((s.text for s in subtasks if s.start_s <= t < s.end_s), subtasks[-1].text)
                asking = asyncio.create_task(probe_sample(ask, args, task, t, label, samples))
            # a late tick delays the rest; catching up in a burst would squeeze the motion and its labels
            due = max(due + 1 / FPS, clock.monotonic())
            await clock.sleep(due - clock.monotonic())
    finally:
        try:
            if capture:
                await sensor.do_command({"stop_capture": True})
            stop = clock.time()
        finally:
            await motion.do_command({"teleop_stop": True})
    if asking:
        await asking
    for _ in range(round(REST_S * FPS)):
        await clock.sleep(1 / FPS)
        referee.see(*await b.look(world, gripper))

    def wall(t: float) -> float:
        i = round(t * FPS)
        return start if i == 0 else stop if i == last else sent[i]

    row = {"controller": "expert", "condition": args.condition, "self_driven": False, "blocks": len(order),
           "episode": tag if capture else None, "seed": seed, "order": list(order), "task": task,
           "success": referee.score.success, "correct": referee.score.correct, "error": "",
           "seconds": round(stop - start, 1), "planned_s": track.t,
           "sequence_window": [start, stop] if capture else None,
           "spans": [{"kind": s.kind, "text": s.text, "start": wall(s.start_s), "end": wall(s.end_s)}
                     for s in spans]}
    if ask:
        row["samples"] = samples
    return row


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
    capture = not (args.no_capture or args.probe)
    out = out_dir / ("probe.jsonl" if args.probe else "ceiling.jsonl" if args.no_capture else "episodes.jsonl")
    orders = b.orders_for(args.condition, args.blocks)
    ask = await start_probe(robot, args.probe) if args.probe else None
    wins = n = 0
    matches: list[bool] = []
    for seed in b.seeds(args.seeds):
        order = b.order_for(seed, orders)
        rows = b.read_rows(out)
        if capture:
            done = b.latest_successes(rows)
            if seed in done:  # recording it again would replace that episode
                print(f"seed {seed}: already recorded, skipped", flush=True)
                continue
            if args.per_order is not None and sum(tuple(r["order"]) == order for r in done.values()) >= args.per_order:
                continue
        elif args.no_capture and any(
                (r["seed"], r["condition"], r["task"]) == (seed, args.condition, b.task_text(order)) for r in rows):
            print(f"seed {seed}: already measured, skipped", flush=True)  # a failure too: no second chances
            continue
        row = await episode(robot, args, seed, order, capture, clock, ask)
        b.append_row(out, row)
        wins, n = wins + row["success"], n + 1
        matches += [s["match"] for s in row.get("samples", []) if "match" in s]
        print(f"seed {seed}: {'ok' if row['success'] else 'FAIL'} {' '.join(order)} ({row['seconds']} s)", flush=True)
    print(f"expert: {wins}/{n}")
    if args.per_order is not None:
        done = b.latest_successes(b.read_rows(out)).values()
        print("recorded per order: " + ", ".join(
            f"{' '.join(o)} {sum(tuple(r['order']) == o for r in done)}" for o in orders))
    if args.probe:
        print(f"{args.probe}: {sum(matches)}/{len(matches)} subtasks matched the label")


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
