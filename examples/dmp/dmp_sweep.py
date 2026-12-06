# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "movement-primitives>=0.9",
#     "pytransform3d>=3.6",
#     "numpy>=1.26",
#     "viam-sdk>=0.85.2",
# ]
# ///
"""Open all 9 drawers of the cell from one recorded demo (demo_drawer.json), and score each.

    uv run examples/dmp/dmp_sweep.py run <machine address> <api key id> <api key> [--images DIR]
        [--service NAME [--visual]]
    uv run examples/dmp/dmp_sweep.py [--demo demo.json] plan --out plans.json   # no robot: plans and checks
    uv run examples/dmp/dmp_sweep.py score --plans plans.json --measured measured.json

`run` works against a machine configured from drawers.json. For each handle whose plan passes the
pre-move checks, it resets the world, plays reach and move-in with MoveThroughJointPositions,
grabs and waits for the jaw to close, pulls, then reads the drawer's sensor. Then it lets go and
retreats. `plan` and `score` split that in two, for driving the arm from another client:
`measured.json` maps each handle's name to {"opened_mm": ..., "holding": ...}.

With --service NAME, the reach, grasp, pull and retreat run through the motion-skills service
(skill drawer_open) instead of the joint plans above: the service plans and checks them, so the
pre-move "safe" flag is ignored. --visual aims at the handle the service finds with its vision
services, near where the cabinet says it is, instead of at the configured pose. The handle is found
first, from the reset pose (where every camera has a clear view; at READY the arm hides the lowest
side handles), then the arm moves to READY and the skill runs on the found pose.

A handle passes when it is safe (pre-move checks), opened (the drawer reads at least OPENED_MIN_MM)
and held (the reading is within HELD_TOL_MM of the commanded pull).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dmp_skill as d
from kinematics import Chain, matrix_to_ov

OPENED_MIN_MM = 150.0
HELD_TOL_MM = 25.0


def build_cases(demo_path: Path = d.DEMO_FILE) -> list[dict]:
    chain = Chain()
    cabinets = d.cabinets_from_config()
    skill = d.fit_skill(json.loads(Path(demo_path).read_text()), cabinets)
    scene = d.cell_scene(cabinets)
    cases = []
    for cab, i in d.handles(cabinets):
        grasp = d.grasp_pose(cabinets[cab], i)
        trajs = d.plan_handle(skill, grasp)
        plans = d.plan_phases(chain, trajs, scene, cab)
        clear = [(c, name) for p in plans.values() for name, c in p.min_clearance_mm.items()]
        closest_mm, closest = min(clear)
        ox, oy, oz, th = matrix_to_ov(grasp[1])
        cases.append(
            {
                "name": f"{cab}/drawer_{i}",
                "cabinet": cab,
                "drawer": i,
                "grasp": {"x": grasp[0][0], "y": grasp[0][1], "z": grasp[0][2], "oX": ox, "oY": oy, "oZ": oz, "theta": th},
                "start_joints_deg": np.degrees(d.READY_Q).round(4).tolist(),
                "waypoints_deg": {ph: d.waypoints_deg(p.q) for ph, p in plans.items()},
                "safe": all(p.ok for p in plans.values()),
                "checks": {ph: p.summary() for ph, p in plans.items()},
                "max_joint_step_deg": round(max(p.max_step_deg for p in plans.values()), 2),
                "min_clearance_mm": round(closest_mm, 1),
                "closest": closest,
                "reach_shape_error_mm": round(d.shape_error_mm(skill.demo["reach"], trajs["reach"]), 1),
            }
        )
    return cases


def score(cases: list[dict], measured: dict[str, dict]) -> dict:
    rows = []
    for c in cases:
        row = {k: c[k] for k in ("name", "safe", "min_clearance_mm", "closest", "max_joint_step_deg", "reach_shape_error_mm")}
        m = measured.get(c["name"])
        if m is not None:
            mm = m.get("opened_mm")
            row["opened_mm"] = mm
            row["holding"] = m.get("holding")
            for k in ("found_mm", "found_err_mm"):
                if m.get(k) is not None:
                    row[k] = m[k]
            if m.get("error"):
                row["error"] = m["error"]
            row["opened"] = mm is not None and mm >= OPENED_MIN_MM
            row["held"] = mm is not None and abs(mm - d.PULL_MM) <= HELD_TOL_MM
            if mm is None:
                del row["opened_mm"]
        rows.append(row)
    summary = {
        "handles": len(rows),
        "safe": sum(r["safe"] for r in rows),
        "run": sum("opened_mm" in r for r in rows),
        "opened": sum(bool(r.get("opened")) for r in rows),
        "held": sum(bool(r.get("held")) for r in rows),
        "failed": sum(bool(r.get("error")) for r in rows),
    }
    return {"summary": summary, "rows": rows}


def print_report(report: dict) -> None:
    cols = ["name", "safe", "opened_mm", "opened", "held", "found_mm", "found_err_mm", "min_clearance_mm", "closest",
            "max_joint_step_deg", "reach_shape_error_mm", "error"]
    print("\t".join(cols))
    for r in report["rows"]:
        print("\t".join(str(r.get(c, "")) for c in cols))
    print(json.dumps(report["summary"], indent=2))


async def run_on_machine(address: str, key_id: str, key: str, cases: list[dict], images: Path | None,
                         service: str | None = None, visual: bool = False,
                         skill: str | None = None) -> dict:
    from viam.components.arm import Arm, JointPositions
    from viam.components.camera import Camera
    from viam.components.generic import Generic
    from viam.services.generic import Generic as GenericService
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.robot.client import RobotClient

    opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    robot = await RobotClient.at_address(address, opts)
    measured = {}
    try:
        arm = Arm.from_robot(robot, "arm")
        gripper = Gripper.from_robot(robot, "gripper")
        world = Generic.from_robot(robot, "sim-world")
        svc = GenericService.from_robot(robot, service) if service else None

        async def play(c: dict, phase: str) -> None:
            await arm.move_through_joint_positions([JointPositions(values=w) for w in c["waypoints_deg"][phase]])

        for c in cases:
            if not svc and not c["safe"]:
                print(c["name"], "skipped: fails the pre-move checks", c["checks"], flush=True)
                continue
            found = {}
            try:
                await world.do_command({"command": "reset"})
                await gripper.open()
                if svc:
                    pose = {"x": d.HANDLE_OUT_MM, "y": 0.0, "z": d.HANDLE_Z_MM[c["drawer"]]}
                    if visual:
                        # scene-cam sees the left and centre cabinets' handles; the right cabinet's only side-on
                        # (80 mm off), so right-cam
                        finder, cam = ("right-finder", "right-cam") if c["cabinet"] == "cabinet-right" else ("handle-finder", "scene-cam")
                        # offset: the 7.5 mm-radius bar's visible front layer sits ~5 mm proud of its axis, and the
                        # cameras see its top (not its underside), so the centre reads 2-4 mm high
                        goal = {"vision": finder, "camera": cam, "label": "handle", "frame": c["cabinet"], "front": "+x",
                                "near": pose, "within_mm": 50, "offset": {"x": -5.0, "z": -3.0}}
                        # look first, from the reset pose: at READY the arm hides the lowest side handles
                        fnd = await svc.do_command({"find": {"goal": goal}})
                        if not fnd.get("ok"):
                            raise RuntimeError(fnd.get("error") or fnd.get("failed"))
                        at = fnd["in_frame"]
                        err = float(np.linalg.norm([at["x"] - pose["x"], at["y"] - pose["y"], at["z"] - pose["z"]]))
                        found = {"found_mm": fnd.get("goal", {}).get("distance_mm"), "found_err_mm": round(err, 1)}
                        goal = {"pose": {"x": at["x"], "y": at["y"], "z": at["z"], "o_z": 1}, "frame": c["cabinet"]}
                    else:
                        goal = {"pose": {**pose, "o_z": 1}, "frame": c["cabinet"]}
                    await arm.move_to_joint_positions(JointPositions(values=c["start_joints_deg"]))
                    res = await svc.do_command({"run": {"skill": skill or "drawer_open", "goal": goal}})
                    if not res.get("ok"):
                        raise RuntimeError(res.get("error") or res.get("failed"))
                    await asyncio.sleep(0.5)
                    readings = await Sensor.from_robot(robot, f"{c['cabinet']}-drawers").get_readings()
                    measured[c["name"]] = {"opened_mm": round(float(readings[f"drawer_{c['drawer']}_open"]) * 1000.0, 1),
                                           "holding": not res.get("warnings"), **found,
                                           "retimed": res.get("retimed"), "duration_s": res.get("duration_s")}
                    print(c["name"], measured[c["name"]], flush=True)
                    continue
                await arm.move_to_joint_positions(JointPositions(values=c["start_joints_deg"]))
                await play(c, "reach")
                await play(c, "move_in")
                await gripper.grab()
                holding = await d.wait_holding(gripper)
                if not holding:
                    print(c["name"], "warning: the jaw did not close on the handle", flush=True)
                await play(c, "pull")
                await asyncio.sleep(0.5)
                readings = await Sensor.from_robot(robot, f"{c['cabinet']}-drawers").get_readings()
                opened_mm = round(float(readings[f"drawer_{c['drawer']}_open"]) * 1000.0, 1)
                if images is not None:
                    imgs, _ = await Camera.from_robot(robot, "scene-cam").get_images()
                    (images / f"{c['cabinet']}_drawer_{c['drawer']}.jpg").write_bytes(imgs[0].data)
                await gripper.open()
                if not await d.wait_released(gripper):
                    print(c["name"], "warning: the jaw did not open within the timeout", flush=True)
                await play(c, "retreat")
                measured[c["name"]] = {"opened_mm": opened_mm, "holding": holding}
                print(c["name"], measured[c["name"]], flush=True)
            except Exception as e:
                measured[c["name"]] = {"error": str(e), **found}
                print(c["name"], "failed:", e, flush=True)
    finally:
        await robot.close()
    return measured


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", default=str(d.DEMO_FILE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("address")
    p_run.add_argument("api_key_id")
    p_run.add_argument("api_key")
    p_run.add_argument("--out", default="dmp_results.json")
    p_run.add_argument("--images", help="directory for one scene-cam frame per handle, after the pull")
    p_run.add_argument("--service", help="run through this motion-skills service (skill drawer_open)")
    p_run.add_argument("--skill", default=None, help="with --service: the skill to run (default drawer_open)")
    p_run.add_argument("--visual", action="store_true", help="with --service: aim at the handle the vision services find, looking from the reset pose first")
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--out", default="dmp_plans.json")
    p_score = sub.add_parser("score")
    p_score.add_argument("--plans", default="dmp_plans.json")
    p_score.add_argument("--measured", required=True)
    p_score.add_argument("--out", default="dmp_results.json")
    args = ap.parse_args()

    if args.cmd == "plan":
        cases = build_cases(Path(args.demo))
        Path(args.out).write_text(json.dumps(cases, indent=1))
        print_report(score(cases, {}))
        return
    if args.cmd == "score":
        cases = json.loads(Path(args.plans).read_text())
        measured = json.loads(Path(args.measured).read_text())
    else:
        if args.skill and not args.service:
            raise SystemExit("--skill needs --service")
        if args.visual and not args.service:
            raise SystemExit("--visual needs --service")
        cases = build_cases(Path(args.demo))
        images = None
        if args.images:
            images = Path(args.images)
            images.mkdir(parents=True, exist_ok=True)
        measured = asyncio.run(run_on_machine(args.address, args.api_key_id, args.api_key, cases, images, args.service, args.visual, args.skill))
    report = score(cases, measured)
    Path(args.out).write_text(json.dumps({"measured": measured, **report}, indent=1))
    print_report(report)


if __name__ == "__main__":
    main()
