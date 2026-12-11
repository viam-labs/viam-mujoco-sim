"""Scripted expert for the bimanual handover: streams both ALOHA arms through the motion service's teleop from
handover.plan(), one episode per seed, and records each episode with capture control.

Usage: uv run python examples/aloha-bimanual-act/expert.py <address> <key-id> <key> [--seeds 0-149] [--no-capture]

Captured runs append {seed, success, duration_s} to episodes.jsonl; --no-capture runs (the held-out ceiling) to
ceiling.jsonl. Both files sit next to this script."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

from google.protobuf import json_format
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.components.sensor import Sensor
from viam.proto.common import Pose, PoseInFrame
from viam.proto.service.motion import MoveRequest
from viam.robot.client import RobotClient
from viam.services.motion import MotionClient

sys.path.insert(0, str(Path(__file__).parent))
import handover as h

HERE = Path(__file__).parent
FPS = 10
SIDES = ("left", "right")
# Pointing down, with the jaws closing along y, across the bar (at theta 90 they straddle it along x and a fingertip
# lands on it).
DOWN = {"o_x": 0.0, "o_y": 0.0, "o_z": -1.0, "theta": 0.0}
REST_S = 1.0  # let the bar settle before scoring


def pose(p: h.Point, home: Pose) -> Pose:
    """Pointing down, except at the home point itself: the arm starts horizontal and can't hold DOWN there."""
    if math.dist(p, (home.x, home.y, home.z)) < 1.0:
        return home
    return Pose(x=p[0], y=p[1], z=p[2], **DOWN)


async def episode(robot, seed: int, capture: bool) -> dict:
    world = Generic.from_robot(robot, "sim-world")
    motion = MotionClient.from_robot(robot, "builtin")
    grippers = {s: Gripper.from_robot(robot, f"{s}-gripper") for s in SIDES}
    sensor = Sensor.from_robot(robot, "capture-control")

    await h.place_bar(world, seed)
    for g in grippers.values():
        await g.open()
    home_poses = {s: (await motion.get_pose(f"{s}-gripper", "world")).pose for s in SIDES}
    tracks = h.plan(seed, *((p.x, p.y, p.z) for p in home_poses.values()))
    planned = max(t.t for t in tracks)

    await motion.do_command({"teleop_stop": True})
    try:
        for side, home in home_poses.items():
            req = MoveRequest(name="builtin", component_name=f"{side}-gripper",
                              destination=PoseInFrame(reference_frame="world", pose=home))
            await motion.do_command({"teleop_start": json_format.MessageToJson(req)})
        if capture:
            await sensor.do_command({"start_capture": True, "frequency_hz": FPS,
                                     "tags": [f"cmd:{h.TASK}", f"seed:{seed}"]})
        grips = dict.fromkeys(SIDES, 0.0)
        t0 = time.monotonic()
        for tick in range(int(planned * FPS) + 5):
            samples = [track.sample(tick / FPS) for track in tracks]
            calls = [motion.do_command({"teleop_move": json_format.MessageToJson(
                PoseInFrame(reference_frame="world", pose=pose(p, home_poses[side]))),
                "component_name": f"{side}-gripper"}) for side, (p, _) in zip(SIDES, samples)]
            for side, (_, grip) in zip(SIDES, samples):
                if grip != grips[side]:
                    grips[side] = grip
                    calls.append(grippers[side].grab() if grip else grippers[side].open())
            await asyncio.gather(*calls)
            await asyncio.sleep(max(0.0, t0 + (tick + 1) / FPS - time.monotonic()))
        streamed = time.monotonic() - t0
    finally:
        try:
            if capture:
                await sensor.do_command({"stop_capture": True})
        finally:
            await motion.do_command({"teleop_stop": True})
    await asyncio.sleep(REST_S)
    return {"seed": seed, "success": await h.score(world, grippers["right"]), "duration_s": round(streamed, 1),
            "planned_s": round(planned, 1)}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("address")
    p.add_argument("key_id")
    p.add_argument("key")
    p.add_argument("--seeds", default=h.TRAIN_SEEDS)
    p.add_argument("--no-capture", action="store_true")
    a = p.parse_args()
    if not a.no_capture and set(h.seeds(a.seeds)) & set(h.seeds(h.EVAL_SEEDS)):
        p.error(f"--seeds overlaps the held-out eval seeds {h.EVAL_SEEDS}: demos there would leak into training")
    out = HERE / ("ceiling.jsonl" if a.no_capture else "episodes.jsonl")
    robot = await RobotClient.at_address(a.address, RobotClient.Options.with_api_key(api_key=a.key, api_key_id=a.key_id))
    wins = n = 0
    try:
        for seed in h.seeds(a.seeds):
            row = await episode(robot, seed, capture=not a.no_capture)
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            wins, n = wins + row["success"], n + 1
            print(f"seed {seed}: {'ok' if row['success'] else 'FAIL'} ({row['duration_s']} s)", flush=True)
    finally:
        await robot.close()
    print(f"expert: {wins}/{n}")


if __name__ == "__main__":
    asyncio.run(main())
