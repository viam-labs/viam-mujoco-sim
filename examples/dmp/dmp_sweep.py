# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "movement-primitives>=0.9",
#     "pytransform3d>=3.6",
#     "numpy>=1.26",
#     "viam-sdk>=0.85.2",
# ]
# ///
"""Fit a DMP to one demo, replay it at the demo's goal, then sweep 20 new goals on the sim UR5e.

    uv run examples/dmp/dmp_sweep.py run <machine address> <api key id> <api key>
    uv run examples/dmp/dmp_sweep.py plan  --out plans.json          # no robot: plans and checks
    uv run examples/dmp/dmp_sweep.py score --plans plans.json --measured measured.json

`run` does everything against a machine configured from ur5e-dmp.json: for the replay and each
goal it moves the arm to the demo's start, plays the planned joint path with
MoveThroughJointPositions, reads GetEndPosition and GetJointPositions, and scores. `plan` and
`score` split that in two, for driving the arm from another client (the PoC drove it through the
Viam MCP server): `measured.json` maps each case name to the GetEndPosition pose
({x, y, z, oX, oY, oZ, theta}).

Pass criteria (from the Sim PoC scope): every goal reached within 5 mm and 3 degrees; no
collisions and no joint-limit hits; shape kept for goals within 200 mm of the demo's goal.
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
from kinematics import Chain, angle_between_deg, matrix_to_ov, ov_to_matrix

POS_TOL_MM = 5.0
ROT_TOL_DEG = 3.0
NEAR_GOAL_MM = 200.0
# "Visibly close to the demo": RMS shape error under 5% of the demo's 690 mm path. This threshold
# is the PoC's own choice; the plot and the per-goal numbers are in the write-up.
SHAPE_TOL_MM = 0.05 * 690.0
# A joint step larger than this between consecutive 10 ms points means the IK changed
# configuration (an elbow or wrist flip), so the arm would not follow the Cartesian path.
FLIP_STEP_DEG = 5.0
WAYPOINT_STRIDE = 10  # send every 10th point (0.1 s apart) to MoveThroughJointPositions


def build_cases() -> tuple[list[dict], d.Trajectory]:
    chain = Chain()
    demo = d.scripted_demo()
    dmp = d.fit(demo)
    q0 = d.solve_start(chain, d.DEMO_START_MM, d.DEMO_START_R)
    targets = [("replay", d.DEMO_GOAL_MM, d.DEMO_GOAL_R, 0.0)] + [
        (f"goal_{g.index:02d}", g.p_mm, g.r, g.offset_mm) for g in d.sample_goals()
    ]
    cases = []
    for name, p, r, offset in targets:
        traj = d.rollout(dmp, p, r)
        plan = d.plan_joints(chain, traj, q0)
        idx = list(range(0, len(plan.q), WAYPOINT_STRIDE))
        if idx[-1] != len(plan.q) - 1:
            idx.append(len(plan.q) - 1)
        cases.append(
            {
                "name": name,
                "goal_offset_mm": round(offset, 1),
                "goal": pose_dict(p, r),
                "start_joints_deg": np.degrees(q0).round(4).tolist(),
                "waypoints_deg": np.degrees(plan.q[idx]).round(4).tolist(),
                "rollout_end_error_mm": float(np.linalg.norm(traj.p_mm[-1] - p)),
                "shape_error_mm": d.shape_error_mm(demo, traj),
                "ik_ok": plan.ik_ok,
                "max_joint_step_deg": plan.max_step_deg,
                "in_limits": plan.in_limits,
                "min_clearance_mm": plan.min_clearance_mm,
                "path_mm": traj.p_mm[::WAYPOINT_STRIDE].round(1).tolist(),
            }
        )
    return cases, demo


def pose_dict(p: np.ndarray, r: np.ndarray) -> dict:
    ox, oy, oz, th = matrix_to_ov(r)
    return {"x": p[0], "y": p[1], "z": p[2], "oX": ox, "oY": oy, "oZ": oz, "theta": th}


def pose_from_dict(pose: dict) -> tuple[np.ndarray, np.ndarray]:
    get = lambda k: float(pose.get(k, 0.0))
    p = np.array([get("x"), get("y"), get("z")])
    return p, ov_to_matrix(get("oX"), get("oY"), get("oZ"), get("theta"))


def score(cases: list[dict], measured: dict[str, dict]) -> dict:
    rows = []
    for c in cases:
        gp, gr = pose_from_dict(c["goal"])
        row = {
            "name": c["name"],
            "goal_offset_mm": c["goal_offset_mm"],
            "shape_error_mm": round(c["shape_error_mm"], 1),
            "flip": c["max_joint_step_deg"] > FLIP_STEP_DEG or not c["ik_ok"],
            "limits_ok": c["in_limits"],
            "collision_free": all(v > 0 for v in c["min_clearance_mm"].values()),
            "min_clearance_mm": round(min(c["min_clearance_mm"].values()), 1),
        }
        if c["name"] in measured:
            mp, mr = pose_from_dict(measured[c["name"]])
            row["pos_error_mm"] = round(float(np.linalg.norm(mp - gp)), 2)
            row["rot_error_deg"] = round(angle_between_deg(mr, gr), 3)
            row["reached"] = row["pos_error_mm"] <= POS_TOL_MM and row["rot_error_deg"] <= ROT_TOL_DEG
        near = c["goal_offset_mm"] <= NEAR_GOAL_MM
        row["shape_ok"] = (c["shape_error_mm"] <= SHAPE_TOL_MM) if near else None
        rows.append(row)
    goals = [r for r in rows if r["name"] != "replay"]
    summary = {
        "goals": len(goals),
        "reached": sum(bool(r.get("reached")) for r in goals),
        "collisions": sum(not r["collision_free"] for r in goals),
        "joint_limit_hits": sum(not r["limits_ok"] for r in goals),
        "configuration_flips": sum(r["flip"] for r in goals),
        "near_goals": sum(r["shape_ok"] is not None for r in goals),
        "near_goals_shape_ok": sum(bool(r["shape_ok"]) for r in goals),
    }
    return {"summary": summary, "rows": rows}


def print_report(report: dict) -> None:
    cols = ["name", "goal_offset_mm", "pos_error_mm", "rot_error_deg", "shape_error_mm",
            "min_clearance_mm", "flip", "reached", "shape_ok"]
    print("\t".join(cols))
    for r in report["rows"]:
        print("\t".join(str(r.get(c, "")) for c in cols))
    print(json.dumps(report["summary"], indent=2))


async def run_on_machine(address: str, key_id: str, key: str, cases: list[dict]) -> dict:
    from viam.components.arm import Arm, JointPositions
    from viam.robot.client import RobotClient

    opts = RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id)
    robot = await RobotClient.at_address(address, opts)
    measured = {}
    try:
        arm = Arm.from_robot(robot, "arm")
        for c in cases:
            await arm.move_to_joint_positions(JointPositions(values=c["start_joints_deg"]))
            await arm.move_through_joint_positions(
                [JointPositions(values=w) for w in c["waypoints_deg"]]
            )
            pose = await arm.get_end_position()
            measured[c["name"]] = {
                "x": pose.x, "y": pose.y, "z": pose.z,
                "oX": pose.o_x, "oY": pose.o_y, "oZ": pose.o_z, "theta": pose.theta,
            }
            print(c["name"], measured[c["name"]], flush=True)
    finally:
        await robot.close()
    return measured


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("address")
    p_run.add_argument("api_key_id")
    p_run.add_argument("api_key")
    p_run.add_argument("--out", default="dmp_results.json")
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--out", default="dmp_plans.json")
    p_score = sub.add_parser("score")
    p_score.add_argument("--plans", default="dmp_plans.json")
    p_score.add_argument("--measured", required=True)
    p_score.add_argument("--out", default="dmp_results.json")
    args = ap.parse_args()

    if args.cmd == "plan":
        cases, _ = build_cases()
        Path(args.out).write_text(json.dumps(cases, indent=1))
        print_report(score(cases, {}))
        return
    if args.cmd == "score":
        cases = json.loads(Path(args.plans).read_text())
        measured = json.loads(Path(args.measured).read_text())
    else:
        cases, _ = build_cases()
        measured = asyncio.run(run_on_machine(args.address, args.api_key_id, args.api_key, cases))
    report = score(cases, measured)
    Path(args.out).write_text(json.dumps({"measured": measured, **report}, indent=1))
    print_report(report)


if __name__ == "__main__":
    main()
