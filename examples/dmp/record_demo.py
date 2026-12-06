# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "movement-primitives>=0.9",
#     "pytransform3d>=3.6",
#     "numpy>=1.26",
#     "viam-sdk>=0.85.2",
# ]
# ///
"""Record the drawer demonstration on the sim, as a hand-guided recording would be made.

    uv run examples/dmp/record_demo.py <machine address> <api key id> <api key> [--out PATH]
        [--capture CTL --recorder NAME]

Against a machine configured from drawers.json: reset, then play the scripted open of
cabinet-center's drawer 1 phase by phase (reach, move in, grab, pull, open, retreat). Meanwhile
GetEndPosition is sampled at about 50 Hz. Writes the samples (mm, orientation vectors), the times
it reached the pre-grasp, held the handle and let go, and how far the drawer opened. Exits 1 if the
drawer opened less than 150 mm.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dmp_skill as d
from kinematics import Chain

OPENED_MIN_MM = 150.0


def demo_waypoints() -> dict[str, list[list[float]]]:
    chain = Chain()
    cabinets = d.cabinets_from_config()
    ideal = d.scripted_recording(chain, d.DEMO_CABINET, cabinets[d.DEMO_CABINET], d.DEMO_DRAWER)
    plans = d.plan_phases(chain, d.load_demo(ideal), d.cell_scene(cabinets), d.DEMO_CABINET)
    bad = {ph: p.summary() for ph, p in plans.items() if not p.ok}
    if bad:
        raise SystemExit(f"the scripted demo fails its own checks: {bad}")
    return {ph: d.waypoints_deg(p.q) for ph, p in plans.items()}


async def record(address: str, key_id: str, key: str, capture: str | None = None, recorder: str | None = None) -> dict:
    from viam.components.arm import Arm, JointPositions
    from viam.components.generic import Generic
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.robot.client import RobotClient

    waypoints = demo_waypoints()
    opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    robot = await RobotClient.at_address(address, opts)
    try:
        arm = Arm.from_robot(robot, "arm")
        gripper = Gripper.from_robot(robot, "gripper")
        drawers = Sensor.from_robot(robot, f"{d.DEMO_CABINET}-drawers")
        await Generic.from_robot(robot, "sim-world").do_command({"command": "reset"})
        await gripper.open()
        await arm.move_to_joint_positions(JointPositions(values=np.degrees(d.READY_Q).tolist()))

        ts: list[float] = []
        rows: list[list[float]] = []
        done = asyncio.Event()
        window = []
        if capture:
            rec, ctl = Sensor.from_robot(robot, recorder), Sensor.from_robot(robot, capture)

            async def mark() -> None:
                await rec.do_command({"mark": True})

            await rec.do_command({"reset": True})
            await ctl.do_command({"start_capture": True, "frequency_hz": 50, "tags": ["drawer_open"]})
            window.append(datetime.now(timezone.utc))
            await asyncio.sleep(0.5)  # capture runs before the arm moves; the still lead-in is trimmed
        t0 = time.monotonic()

        async def sample() -> None:
            while not done.is_set():
                t = time.monotonic()
                pose = await arm.get_end_position()
                ts.append(round(t - t0, 4))
                rows.append([pose.x, pose.y, pose.z, pose.o_x, pose.o_y, pose.o_z, pose.theta])
                await asyncio.sleep(max(0.0, 0.02 - (time.monotonic() - t)))

        async def play(phase: str) -> None:
            await arm.move_through_joint_positions([JointPositions(values=w) for w in waypoints[phase]])

        sampler = asyncio.create_task(sample())
        marks = {}
        try:
            await play("reach")
            if capture:
                await mark()
            marks["pregrasp_t"] = time.monotonic() - t0
            await play("move_in")
            if capture:
                await mark()
            await gripper.grab()
            holding = await d.wait_holding(gripper)
            marks["grasp_t"] = time.monotonic() - t0
            await play("pull")
            await asyncio.sleep(0.5)
            opened_mm = float((await drawers.get_readings())[f"drawer_{d.DEMO_DRAWER}_open"]) * 1000.0
            if capture:
                await mark()
            await gripper.open()
            if not await d.wait_released(gripper):
                print("warning: the jaw did not open within the timeout", flush=True)
            marks["release_t"] = time.monotonic() - t0
            await play("retreat")
            await asyncio.sleep(0.2)
        finally:
            done.set()
            try:
                await sampler
            finally:
                if capture:
                    await ctl.do_command({"stop_capture": True})
                    window.append(datetime.now(timezone.utc))
                    print(f"capture window: {window[0].isoformat()} .. {window[1].isoformat()}", flush=True)
    finally:
        await robot.close()
    return {
        "cabinet": d.DEMO_CABINET,
        "drawer": d.DEMO_DRAWER,
        "t": ts,
        "pose": rows,
        **{k: round(v, 4) for k, v in marks.items()},
        "start_joints_deg": np.degrees(d.READY_Q).tolist(),
        "holding": holding,
        "opened_mm": round(opened_mm, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("address")
    ap.add_argument("api_key_id")
    ap.add_argument("api_key")
    ap.add_argument("--out", default=str(d.DEMO_FILE))
    ap.add_argument("--capture", default=None, help="capture-control sensor; records a sequence (with --recorder)")
    ap.add_argument("--recorder", default=None, help="recorder sensor to send marks to (with --capture)")
    args = ap.parse_args()
    if bool(args.capture) != bool(args.recorder):
        raise SystemExit("--capture and --recorder go together")
    rec = asyncio.run(record(args.address, args.api_key_id, args.api_key, args.capture, args.recorder))
    summary = f"{len(rec['t'])} samples over {rec['t'][-1]:.1f} s; holding={rec['holding']}; drawer opened {rec['opened_mm']} mm"
    if rec["opened_mm"] < OPENED_MIN_MM:
        print(f"{summary}; below {OPENED_MIN_MM} mm, {args.out} not written")
        sys.exit(1)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(f"{summary} -> {args.out}")


if __name__ == "__main__":
    main()
