# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "movement-primitives>=0.9",
#     "pytransform3d>=3.6",
#     "numpy>=1.26",
#     "viam-sdk>=0.85.2",
# ]
# ///
"""Record the wipe demonstration on the sim, as a hand-guided recording would be made.

    uv run examples/dmp/record_wipe.py <machine address> <api key id> <api key> [--out PATH]
        [--capture CTL --recorder NAME] [--size WxH]

Against a machine configured from wipe.json: reset, grab (the pad extends), go to ready, then play
the scripted approach, press and --size (default 200x200 mm) zigzag phase by phase. Meanwhile GetEndPosition is
sampled at about 50 Hz and the pad's compression at 20 Hz. Writes the samples (mm, orientation
vectors), the times the wipe started and ended, and the compression range between them. Exits 1
if the compression left COMPRESSION_MM (contact not held) or the pad did not extend.

With --capture the recorder is told the goal (the table's origin) and params (w_mm, h_mm) after its reset.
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
import wipe_skill as w
from kinematics import Chain


def parse_size(text: str) -> tuple[float, float]:
    """"WxH" in mm."""
    try:
        sw, sh = (float(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WxH in mm, got {text!r}") from None
    if sw <= 0 or sh <= 0:
        raise argparse.ArgumentTypeError(f"a size must be positive, got {text!r}")
    return sw, sh


def demo_waypoints(size=(w.DEMO_W_MM, w.DEMO_H_MM)) -> dict[str, list[list[float]]]:
    chain = Chain()
    ideal = w.scripted_recording(chain, *size)
    _, p = w.load_wipe(ideal)
    approach, press = w.approach_and_press(chain)
    wipe = d.Trajectory(np.arange(len(p)) * d.DT_S, w.patch_to_world(p), [w.R_TOOL] * len(p))
    plans, q = {}, d.READY_Q
    for name, traj in (("approach", approach), ("press", press), ("wipe", wipe)):
        plans[name] = d.plan_joints(chain, traj, q, w.cell_scene())
        q = plans[name].q[-1]
    bad = {ph: p.summary() for ph, p in plans.items() if not p.ok}
    if bad:
        raise SystemExit(f"the scripted demo fails its own checks: {bad}")
    return {
        ph: d.waypoints_deg(p.q, d.WAYPOINT_STRIDE if ph == "approach" else w.PLAYBACK_STRIDE)
        for ph, p in plans.items()
    }


async def record(
    address: str,
    key_id: str,
    key: str,
    capture: str | None = None,
    recorder: str | None = None,
    size=(w.DEMO_W_MM, w.DEMO_H_MM),
) -> dict:
    from viam.components.arm import Arm, JointPositions
    from viam.components.generic import Generic
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.robot.client import RobotClient

    waypoints = demo_waypoints(size)
    opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    robot = await RobotClient.at_address(address, opts)
    try:
        arm = Arm.from_robot(robot, "arm")
        wiper = Gripper.from_robot(robot, "wiper")
        await Generic.from_robot(robot, "sim-world").do_command({"command": "reset"})
        await wiper.grab()
        if not await w.wait_jaw(wiper, "closed"):
            raise SystemExit("the pad did not extend; the arm was not moved")
        await arm.move_to_joint_positions(JointPositions(values=np.degrees(d.READY_Q).tolist()))

        ts: list[float] = []
        rows: list[list[float]] = []
        comp: list[tuple[float, float]] = []  # (t, compression mm)
        done = asyncio.Event()
        window = []
        if capture:
            rec, ctl = Sensor.from_robot(robot, recorder), Sensor.from_robot(robot, capture)

            async def mark() -> None:
                await rec.do_command({"mark": True})

            await rec.do_command({"reset": True})
            res = await rec.do_command({"goal": w.wipe_goal(), "params": {"w_mm": size[0], "h_mm": size[1]}})
            if "error" in res:
                raise SystemExit(f"recorder rejected the goal: {res['error']}")
            await ctl.do_command({"start_capture": True, "frequency_hz": 50, "tags": ["wipe_patch"]})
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

        async def poll_compression() -> None:
            while not done.is_set():
                t = time.monotonic()
                meta = (await wiper.is_holding_something()).meta
                comp.append((t - t0, w.compression_mm(meta)))
                await asyncio.sleep(max(0.0, 0.05 - (time.monotonic() - t)))

        async def play(phase: str) -> None:
            await arm.move_through_joint_positions(
                [JointPositions(values=v) for v in waypoints[phase]]
            )

        tasks = [asyncio.create_task(sample()), asyncio.create_task(poll_compression())]
        marks = {}
        try:
            await play("approach")
            if capture:
                await mark()
            await play("press")
            if capture:
                await mark()
            marks["wipe_start_t"] = time.monotonic() - t0
            await play("wipe")
            marks["wipe_end_t"] = time.monotonic() - t0
        finally:
            done.set()
            errs = await asyncio.gather(*tasks, return_exceptions=True)
            if capture:
                await asyncio.sleep(0.2)
                await ctl.do_command({"stop_capture": True})
                window.append(datetime.now(timezone.utc))
                print(f"capture window: {window[0].isoformat()} .. {window[1].isoformat()}", flush=True)
        for e in errs:
            if isinstance(e, BaseException):
                raise e
        await wiper.open()  # its 20 mm retraction lifts the pad off the table
    finally:
        await robot.close()
    held = [c for t, c in comp if marks["wipe_start_t"] <= t <= marks["wipe_end_t"]]
    if not held:
        raise SystemExit("no compression samples were taken during the wipe")
    return {
        "t": ts,
        "pose": rows,
        **{k: round(v, 4) for k, v in marks.items()},
        "window": f"{window[0].isoformat()} .. {window[1].isoformat()}" if len(window) == 2 else None,
        "start_joints_deg": np.degrees(d.READY_Q).tolist(),
        "compression_mm": [round(min(held), 2), round(max(held), 2)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("address")
    ap.add_argument("api_key_id")
    ap.add_argument("api_key")
    ap.add_argument("--out", default=None, help="default: demo_wipe.json, only for the default size")
    ap.add_argument("--capture", default=None, help="capture-control sensor; records a sequence (with --recorder)")
    ap.add_argument("--recorder", default=None, help="recorder sensor to send marks to (with --capture)")
    ap.add_argument("--size", type=parse_size, default=(w.DEMO_W_MM, w.DEMO_H_MM), metavar="WxH",
                    help="patch size in mm (default 200x200)")
    args = ap.parse_args()
    if bool(args.capture) != bool(args.recorder):
        raise SystemExit("--capture and --recorder go together")
    if args.out is None and args.size == (w.DEMO_W_MM, w.DEMO_H_MM):
        args.out = str(w.DEMO_FILE)  # the M1 demo file stays the 200 x 200 demo's
    rec = asyncio.run(record(args.address, args.api_key_id, args.api_key, args.capture, args.recorder, args.size))
    lo, hi = w.COMPRESSION_MM
    c = rec["compression_mm"]
    rec.pop("window")  # record_set.py reads it; the demo file does not keep it
    summary = f"{len(rec['t'])} samples over {rec['t'][-1]:.1f} s; compression {c} mm"
    ok = c is not None and lo <= c[0] and c[1] <= hi
    if args.out is None:
        print(f"{summary}; not the default demo, no --out given: nothing written")
        sys.exit(0 if ok else 1)
    if not ok:
        print(f"{summary}; outside {w.COMPRESSION_MM}, {args.out} not written")
        sys.exit(1)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(f"{summary} -> {args.out}")


if __name__ == "__main__":
    main()
