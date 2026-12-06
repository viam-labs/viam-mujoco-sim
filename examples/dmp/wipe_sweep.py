# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "movement-primitives>=0.9",
#     "pytransform3d>=3.6",
#     "numpy>=1.26",
#     "viam-sdk>=0.85.2",
# ]
# ///
"""Wipe 8 table patches three ways and score each with the touch grid.

    uv run examples/dmp/wipe_sweep.py [--demo demo_wipe.json] run <machine address> <api key id> <api key>
        [--out wipe_results.json] [--images DIR] [--methods dmp,naive,constrained] [--patches 200x200,...]
        [--service NAME]

`run` works against a machine configured from wipe.json. Per case it resets the world, extends the
pad, plays the DMP's approach and press (so every method starts pressed at the same corner), then
wipes: "dmp" plays the DMP's joint plan; "naive" and "constrained" ask the motion service for each
corner of the zigzag in turn (constrained keeps a straight line and the tool orientation). It
scores the cells the pad touched (coverage of the patch, overspill outside it), whether the pad's
compression stayed in COMPRESSION_MM, and the stops in the flange's speed. For the planner
methods plan_s is planning and execution together; the DMP's is rollout + IK + checks, offline.

With --service NAME, only the dmp method runs, through the motion-skills service (skill wipe_patch:
approach, press and wipe in one move), on the patches the skill's w_mm/h_mm range allows (100-400 x
100-300; the others are skipped). Stops and compression are then counted over the wipe window only
(w.wipe_window), taken from the end-position samples.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dmp_skill as d
import wipe_skill as w
from kinematics import Chain, matrix_to_ov

METHODS = ("dmp", "naive", "constrained")
# constrained: 1 deg is loose enough to plan; 5 deg across the 100 mm pad would be 8.7 mm of tilt
LINE_TOL_MM, ORIENT_TOL_DEG = 2.0, 1.0
# Frame-name pairs the planner may let touch: the extended (":closed") copies of the wiper's pad
# against the table top. Names as the machine reports them (`<component>:<geom>[:open|:closed]`):
# without these every pressed goal fails on "table:top and wiper:pad_plate:closed".
ALLOWED: list[tuple[str, str]] = [
    (f"wiper:{g}:closed", "table:top") for g in ["pad_plate", *(f"pad_{i}" for i in range(15))]
]


def build_cases(demo_path: Path = w.DEMO_FILE) -> list[dict]:
    """One case per patch and method. Every method shares the DMP plan's approach and press (so all
    three start pressed at the same corner); the dmp case also carries the wipe. plan_s: the DMP's
    rollout + IK + checks for the wipe; the planner's is measured on the machine."""
    chain = Chain()
    skill = w.fit(*w.load_wipe(json.loads(Path(demo_path).read_text())))
    scene = w.cell_scene()
    approach, press = w.approach_and_press(chain)
    origin = w.table_origin()
    cases = []
    for wd, h in w.PATCHES:
        plans, q = {}, d.READY_Q
        for name, traj in (("approach", approach), ("press", press)):
            plans[name] = d.plan_joints(chain, traj, q, scene)
            q = plans[name].q[-1]
        t0 = time.perf_counter()  # the wipe's own cost: rollout, IK and checks
        y = w.rollout(skill, wd, h)
        wipe = d.Trajectory(np.arange(len(y)) * d.DT_S, w.patch_to_world(y), [w.R_TOOL] * len(y))
        plans["wipe"] = d.plan_joints(chain, wipe, q, scene)
        plan_s = time.perf_counter() - t0
        corners_world = (
            origin + np.column_stack([w.corners(wd, h), np.full(8, w.TRAVEL_MM - w.PRESS_MM)])
        ).tolist()
        for m in METHODS:
            names = ("approach", "press", "wipe") if m == "dmp" else ("approach", "press")
            c = {
                "name": f"{wd}x{h}/{m}",
                "w": wd,
                "h": h,
                "method": m,
                "safe": all(plans[n].ok for n in names),
                "checks": {n: plans[n].summary() for n in names},
                "approach_deg": d.waypoints_deg(plans["approach"].q),
                "press_deg": d.waypoints_deg(plans["press"].q, w.PLAYBACK_STRIDE),
                "corners_world": corners_world,
            }
            if m == "dmp":
                c["wipe_deg"] = d.waypoints_deg(plans["wipe"].q, w.PLAYBACK_STRIDE)
                c["plan_s"] = round(plan_s, 3)
            cases.append(c)
    return cases


def score(cases: list[dict], measured: dict[str, dict]) -> dict:
    rows = []
    for c in cases:
        row = {k: c.get(k) for k in ("name", "w", "h", "method", "safe", "plan_s")}
        m = measured.get(c["name"])
        if m is not None:
            if m.get("error"):
                row["error"] = m["error"]
            else:
                row["plan_s"] = m.get("plan_s", row["plan_s"])
                cov, over = w.coverage(set(m["touched"]), c["w"], c["h"])
                lo, hi = m["compression_mm"]
                row.update(
                    exec_s=m["exec_s"],
                    stops=m["stops"],
                    coverage_pct=round(cov, 1),
                    overspill=over,
                    contact_held=w.COMPRESSION_MM[0] <= lo and hi <= w.COMPRESSION_MM[1],
                )
        rows.append(row)
    summary = {
        "cases": len(rows),
        "safe": sum(bool(r["safe"]) for r in rows),
        "run": sum("coverage_pct" in r for r in rows),
        "failed": sum(bool(r.get("error")) for r in rows),
    }
    return {"summary": summary, "rows": rows}


def print_report(report: dict) -> None:
    cols = [
        "name",
        "safe",
        "plan_s",
        "exec_s",
        "stops",
        "coverage_pct",
        "overspill",
        "contact_held",
        "error",
    ]
    print("\t".join(cols))
    for r in report["rows"]:
        print("\t".join(str(r.get(c, "")) for c in cols))
    print(json.dumps(report["summary"], indent=2))


async def run_on_machine(
    address: str,
    key_id: str,
    key: str,
    cases: list[dict],
    images: Path | None,
    service: str | None = None,
    skill: str | None = None,
) -> dict:
    from viam.components.arm import Arm, JointPositions
    from viam.components.camera import Camera
    from viam.components.generic import Generic
    from viam.services.generic import Generic as GenericService
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.proto.common import Pose, PoseInFrame
    from viam.proto.service.motion import CollisionSpecification, Constraints, LinearConstraint
    from viam.robot.client import RobotClient
    from viam.services.motion import MotionClient

    opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    robot = await RobotClient.at_address(address, opts)
    measured = {}
    try:
        arm = Arm.from_robot(robot, "arm")
        wiper = Gripper.from_robot(robot, "wiper")
        grid = Sensor.from_robot(robot, "table-grid")
        world = Generic.from_robot(robot, "sim-world")
        motion = MotionClient.from_robot(robot, "builtin")
        svc = GenericService.from_robot(robot, service) if service else None
        ox, oy, oz, theta = matrix_to_ov(w.R_TOOL)

        async def play(waypoints: list[list[float]]) -> None:
            await arm.move_through_joint_positions([JointPositions(values=v) for v in waypoints])

        def poll(fn, hz: float, out: list, stop: asyncio.Event) -> asyncio.Task:
            async def loop() -> None:
                while not stop.is_set():
                    t = time.monotonic()
                    out.append((t, await fn()))
                    await asyncio.sleep(max(0.0, 1.0 / hz - (time.monotonic() - t)))

            return asyncio.create_task(loop())

        async def end_xyz():
            p = await arm.get_end_position()
            return [p.x, p.y, p.z]

        async def compression():
            return w.compression_mm((await wiper.is_holding_something()).meta)

        for c in cases:
            if not svc and not c["safe"]:
                print(c["name"], "skipped: fails the pre-move checks", c["checks"], flush=True)
                continue
            try:
                await world.do_command({"command": "reset"})
                if not svc:  # the service's grab does the extend
                    await wiper.grab()
                    if not await w.wait_jaw(wiper, "closed"):
                        raise RuntimeError("pad did not extend")
                await arm.move_to_joint_positions(
                    JointPositions(values=np.degrees(d.READY_Q).tolist())
                )
                if not svc:
                    await play(c["approach_deg"])
                    await play(c["press_deg"])

                stop = asyncio.Event()
                touched_s, comp, pos = [], [], []
                tasks = [
                    poll(grid.get_readings, 20, touched_s, stop),
                    poll(compression, 20, comp, stop),
                    poll(end_xyz, 50, pos, stop),
                ]
                plan_s = None if svc else c.get("plan_s")
                t0 = time.monotonic()
                try:
                    if svc:
                        # the table frame's origin is the grid corner on the surface
                        goal = {"pose": {"x": 0, "y": 0, "z": 0, "o_z": 1}, "frame": "table"}
                        res = await svc.do_command(
                            {"run": {"skill": skill or "wipe_patch", "goal": goal, "params": {"w_mm": c["w"], "h_mm": c["h"]}}}
                        )
                        if not res.get("ok"):
                            raise RuntimeError(res.get("error") or res.get("failed"))
                    elif c["method"] == "dmp":
                        await play(c["wipe_deg"])
                    else:
                        constraints = Constraints(
                            linear_constraint=(
                                [
                                    LinearConstraint(
                                        line_tolerance_mm=LINE_TOL_MM,
                                        orientation_tolerance_degs=ORIENT_TOL_DEG,
                                    )
                                ]
                                if c["method"] == "constrained"
                                else []
                            ),
                            collision_specification=[
                                CollisionSpecification(
                                    allows=[
                                        CollisionSpecification.AllowedFrameCollisions(
                                            frame1=a, frame2=b
                                        )
                                        for a, b in ALLOWED
                                    ]
                                )
                            ],
                        )
                        plan_s, legs = 0.0, []
                        for x, y, z in c["corners_world"][1:]:
                            tm = time.monotonic()
                            await motion.move(
                                component_name="wiper",
                                destination=PoseInFrame(
                                    reference_frame="world",
                                    pose=Pose(x=x, y=y, z=z, o_x=ox, o_y=oy, o_z=oz, theta=theta),
                                ),
                                constraints=constraints,
                            )
                            legs.append(round(time.monotonic() - tm, 2))
                            plan_s += legs[-1]
                    exec_s = time.monotonic() - t0
                finally:
                    stop.set()
                    errs = await asyncio.gather(*tasks, return_exceptions=True)
                for e in errs:  # reached only if the wipe succeeded: don't mask its error
                    if isinstance(e, BaseException):
                        raise e
                cells = set()
                for _, r in touched_s:
                    cells |= w.touched(r)
                t = np.array([t for t, _ in pos])
                p = np.array([v for _, v in pos])
                if svc:  # the run is approach + press + wipe + lift: score the wipe's window
                    origin = w.table_origin()
                    win = w.wipe_window(p, origin[:2], origin[2] + 90.0)
                    if win is None:
                        raise RuntimeError("the end position never wiped below the touching height")
                    i, j = win
                    comp = [(ts, v) for ts, v in comp if t[i] <= ts <= t[j]]
                    t, p = t[i : j + 1], p[i : j + 1]
                cs = [v for _, v in comp]
                if not cs:
                    raise RuntimeError("no compression samples were taken during the wipe")
                if images is not None:
                    imgs, _ = await Camera.from_robot(robot, "scene-cam").get_images()
                    (images / f"{c['name'].replace('/', '_')}.jpg").write_bytes(imgs[0].data)
                await wiper.open()  # the retraction is the lift
                measured[c["name"]] = {
                    "touched": sorted(cells),
                    "compression_mm": [round(min(cs), 2), round(max(cs), 2)],
                    "exec_s": round(exec_s, 2),
                    "stops": w.count_stops(t, p),
                    "plan_s": round(plan_s, 2) if plan_s is not None else None,
                }
                if c["method"] != "dmp":
                    measured[c["name"]]["legs_s"] = legs
                print(c["name"], measured[c["name"]], flush=True)
            except Exception as e:
                measured[c["name"]] = {"error": str(e)}
                with contextlib.suppress(Exception):
                    await wiper.open()  # best effort: leave the pad retracted
                print(c["name"], "failed:", e, flush=True)
    finally:
        await robot.close()
    return measured


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", default=str(w.DEMO_FILE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("address")
    p_run.add_argument("api_key_id")
    p_run.add_argument("api_key")
    p_run.add_argument("--out", default="wipe_results.json")
    p_run.add_argument(
        "--images", help="directory for one scene-cam frame per case, after the wipe"
    )
    p_run.add_argument("--service", help="run the dmp method through this motion-skills service (skill wipe_patch)")
    p_run.add_argument("--skill", default=None, help="with --service: the skill to run (default wipe_patch)")
    p_run.add_argument("--methods", default=",".join(METHODS))
    p_run.add_argument("--patches", help="e.g. 200x200,400x360 (default: all)")
    args = ap.parse_args()

    if args.skill and not args.service:
        raise SystemExit("--skill needs --service")
    methods = ["dmp"] if args.service else args.methods.split(",")
    patches = set(args.patches.split(",")) if args.patches else None
    cases = [
        c
        for c in build_cases(Path(args.demo))
        if c["method"] in methods and (patches is None or f"{c['w']}x{c['h']}" in patches)
    ]
    if args.service:
        # compression is also scored over the trimmed wipe window, like the stops
        for c in cases:
            if not (100 <= c["w"] <= 400 and 100 <= c["h"] <= 300):
                print(f"{c['name']} skipped: outside the skill's 100-400 x 100-300 range", flush=True)
        cases = [c for c in cases if 100 <= c["w"] <= 400 and 100 <= c["h"] <= 300]
    if not cases:
        raise SystemExit("no case matches --methods / --patches")
    images = None
    if args.images:
        images = Path(args.images)
        images.mkdir(parents=True, exist_ok=True)
    measured = asyncio.run(
        run_on_machine(args.address, args.api_key_id, args.api_key, cases, images, args.service, args.skill)
    )
    report = score(cases, measured)
    Path(args.out).write_text(json.dumps({"measured": measured, **report}, indent=1))
    print_report(report)


if __name__ == "__main__":
    main()
