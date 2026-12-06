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
        [--capture CTL --recorder NAME] [--cabinet NAME] [--drawer N] [--start-offset DX,DY,DZ]

Against a machine configured from drawers.json: reset, then play the scripted open of
--cabinet's --drawer (default cabinet-center's drawer 1) phase by phase (reach, move in, grab, pull, open, retreat). Meanwhile
GetEndPosition is sampled at about 50 Hz. Writes the samples (mm, orientation vectors), the times
it reached the pre-grasp, held the handle and let go, and how far the drawer opened. Exits 1 if the
drawer opened less than 150 mm.

--start-offset (mm, default 0,0,0) moves the flange off the ready pose before the reach, so a set of
recordings starts from different places. With --capture the recorder is told the drawer's goal (as
dmp_sweep.py sends it) after its reset.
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


def parse_offset(text: str) -> tuple[float, float, float]:
    """"DX,DY,DZ" in mm."""
    try:
        dx, dy, dz = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected DX,DY,DZ in mm, got {text!r}") from None
    return dx, dy, dz


def demo_waypoints(
    cabinet: str = d.DEMO_CABINET, drawer: int = d.DEMO_DRAWER, start_offset=(0.0, 0.0, 0.0)
) -> dict[str, list[list[float]]]:
    chain = Chain()
    cabinets = d.cabinets_from_config()
    if cabinet not in cabinets or not 0 <= drawer < len(d.HANDLE_Z_MM):
        raise SystemExit(f"unknown cabinet/drawer {cabinet}/{drawer}: cabinets are {sorted(cabinets)}")
    ideal = d.scripted_recording(chain, cabinet, cabinets[cabinet], drawer, start_offset)
    q_start = d.start_pose(chain, start_offset)[0]
    plans = d.plan_phases(chain, d.load_demo(ideal), d.cell_scene(cabinets), cabinet, q_start)
    bad = {ph: p.summary() for ph, p in plans.items() if not p.ok}
    if bad:
        raise SystemExit(f"the scripted demo fails its own checks: {bad}")
    return {ph: d.waypoints_deg(p.q) for ph, p in plans.items()}


async def record(
    address: str,
    key_id: str,
    key: str,
    capture: str | None = None,
    recorder: str | None = None,
    cabinet: str = d.DEMO_CABINET,
    drawer: int = d.DEMO_DRAWER,
    start_offset=(0.0, 0.0, 0.0),
) -> dict:
    from viam.components.arm import Arm, JointPositions
    from viam.components.generic import Generic
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.robot.client import RobotClient

    waypoints = demo_waypoints(cabinet, drawer, start_offset)
    q_start = d.start_pose(Chain(), start_offset)[0]
    opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    robot = await RobotClient.at_address(address, opts)
    try:
        arm = Arm.from_robot(robot, "arm")
        gripper = Gripper.from_robot(robot, "gripper")
        drawers = Sensor.from_robot(robot, f"{cabinet}-drawers")
        await Generic.from_robot(robot, "sim-world").do_command({"command": "reset"})
        await gripper.open()
        await arm.move_to_joint_positions(JointPositions(values=np.degrees(d.READY_Q).tolist()))
        if any(start_offset):
            await arm.move_to_joint_positions(JointPositions(values=np.degrees(q_start).tolist()))

        ts: list[float] = []
        rows: list[list[float]] = []
        done = asyncio.Event()
        window = []
        if capture:
            rec, ctl = Sensor.from_robot(robot, recorder), Sensor.from_robot(robot, capture)

            async def mark() -> None:
                await rec.do_command({"mark": True})

            await rec.do_command({"reset": True})
            res = await rec.do_command({"goal": d.drawer_goal(cabinet, drawer)})
            if "error" in res:
                raise SystemExit(f"recorder rejected the goal: {res['error']}")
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
            opened_mm = float((await drawers.get_readings())[f"drawer_{drawer}_open"]) * 1000.0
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
        "cabinet": cabinet,
        "drawer": drawer,
        "t": ts,
        "pose": rows,
        **{k: round(v, 4) for k, v in marks.items()},
        "window": f"{window[0].isoformat()} .. {window[1].isoformat()}" if len(window) == 2 else None,
        "start_joints_deg": np.degrees(q_start).tolist(),
        "holding": holding,
        "opened_mm": round(opened_mm, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("address")
    ap.add_argument("api_key_id")
    ap.add_argument("api_key")
    ap.add_argument("--out", default=None, help="default: demo_drawer.json, only for the default cabinet/drawer/offset")
    ap.add_argument("--capture", default=None, help="capture-control sensor; records a sequence (with --recorder)")
    ap.add_argument("--recorder", default=None, help="recorder sensor to send marks to (with --capture)")
    ap.add_argument("--cabinet", default=d.DEMO_CABINET, help="cabinet to open (default %(default)s)")
    ap.add_argument("--drawer", type=int, default=d.DEMO_DRAWER, help="its drawer, 0-2 (default %(default)s)")
    ap.add_argument("--start-offset", type=parse_offset, default=(0.0, 0.0, 0.0), metavar="DX,DY,DZ",
                    help="mm to move the flange off the ready pose before the reach (default 0,0,0)")
    args = ap.parse_args()
    if bool(args.capture) != bool(args.recorder):
        raise SystemExit("--capture and --recorder go together")
    default_run = (args.cabinet, args.drawer, args.start_offset) == (d.DEMO_CABINET, d.DEMO_DRAWER, (0.0, 0.0, 0.0))
    if args.out is None and default_run:
        args.out = str(d.DEMO_FILE)  # the M1 demo file stays the default demo's
    rec = asyncio.run(record(args.address, args.api_key_id, args.api_key, args.capture, args.recorder,
                                 args.cabinet, args.drawer, args.start_offset))
    rec.pop("window")  # record_set.py reads it; the demo file does not keep it
    summary = f"{len(rec['t'])} samples over {rec['t'][-1]:.1f} s; holding={rec['holding']}; drawer opened {rec['opened_mm']} mm"
    if args.out is None:
        print(f"{summary}; not the default demo, no --out given: nothing written")
        sys.exit(0 if rec["opened_mm"] >= OPENED_MIN_MM else 1)
    if rec["opened_mm"] < OPENED_MIN_MM:
        print(f"{summary}; below {OPENED_MIN_MM} mm, {args.out} not written")
        sys.exit(1)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(f"{summary} -> {args.out}")


if __name__ == "__main__":
    main()
