"""Open a drawer anywhere in the cell from one recorded demonstration.

The demo (record_demo.py) is split at the pre-grasp pose, the grasp and the release. The reach
(ready to pre-grasp) is a Cartesian DMP: its goal moves to each new handle and the demo's shape
bends to it. The move-in, pull and retreat are the demo's own segments carried rigidly from the
demo handle's grasp frame onto the target's, so they follow that cabinet's slide axis however it
is turned. A DMP fitted in the handle frame and rolled out to the same relative goal would only
reproduce the demo, so those segments aren't fitted.

Positions are millimetres and orientations rotation matrices at the API boundary, as in
kinematics.py. Inside the DMP, positions are metres and orientations unit quaternions (w, x, y, z),
which is what movement_primitives expects.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytransform3d.rotations as pr
from movement_primitives.dmp import CartesianDMP

from kinematics import Box, Chain, Scene, angle_between_deg, matrix_to_ov, ov_to_matrix, rot_y

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "drawers.json"
DEMO_FILE = HERE / "demo_drawer.json"

DT_S = 0.01
N_WEIGHTS = 25
HOME_Q = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])  # the UR5e's home keyframe; reset goes there
# Home with the base turned to face the cabinets: every run moves here first, and every reach starts
# here. From home itself the reach to the right-hand cabinet passes over the base axis.
READY_Q = np.radians([-180.0, -90.0, 90.0, -90.0, -90.0, 0.0])

# cabinet.xml in mm, in the cabinet's frame: origin on the floor under the middle of the front
# face, +x out of the front (a drawer opens along +x), z up.
HANDLE_Z_MM = (210.0, 390.0, 570.0)
HANDLE_OUT_MM = 35.0  # the bar's centre, in front of the drawer front
CAB_W_MM, CAB_D_MM, CAB_H_MM, PANEL_MM, PLINTH_MM = 450.0, 450.0, 700.0, 18.0, 120.0

# The grasp: the 2F-85 level, pointing into the cabinet, its fingers opening up and down across
# the horizontal bar, the fingertips GRASP_DEPTH_MM past the bar's centre.
TCP_MM = 155.8
GRASP_DEPTH_MM = 15.0
R_GRASP_LOCAL = rot_y(np.radians(-90.0))  # tool z = -x (into the cabinet), tool x = +z
PREGRASP_MM = 100.0
PULL_MM = 200.0
RETREAT_MM = 50.0  # enough for the fingertips to clear the bar; 100 folds the arm into the floor at drawer 0

# The scripted demonstration record_demo.py plays: which drawer, how long each phase takes, and
# the reach's arc (it lifts DEMO_ARC_MM at mid-move, like a hand-guided move would).
DEMO_CABINET, DEMO_DRAWER = "cabinet-center", 1
REACH_S, MOVE_IN_S, PULL_S, RETREAT_S = 3.0, 1.0, 2.0, 1.0
DEMO_ARC_MM = 80.0
PHASES = ("reach", "move_in", "pull", "retreat")
CONTACT_PHASES = ("move_in", "pull")  # the gripper may touch the target cabinet's drawer front

# A joint step larger than this between consecutive 10 ms points means the IK changed
# configuration (an elbow or wrist flip), so the arm would not follow the Cartesian path.
FLIP_STEP_DEG = 5.0
WAYPOINT_STRIDE = 10  # send every 10th point (0.1 s apart) to MoveThroughJointPositions


def min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def to_pq(p_mm: np.ndarray, r: np.ndarray) -> np.ndarray:
    """mm + matrix to the DMP's [x, y, z (m), qw, qx, qy, qz]."""
    return np.concatenate([p_mm / 1000.0, pr.quaternion_from_matrix(r)])


def from_pq(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return y[:3] * 1000.0, pr.matrix_from_quaternion(y[3:])


@dataclass
class Trajectory:
    t: np.ndarray  # s
    p_mm: np.ndarray  # (n, 3)
    r: list[np.ndarray]  # n rotation matrices

    def pq(self) -> np.ndarray:
        out = np.array([to_pq(p, r) for p, r in zip(self.p_mm, self.r)])
        for i in range(1, len(out)):  # q and -q are the same turn: keep the quaternions continuous
            if out[i, 3:] @ out[i - 1, 3:] < 0:
                out[i, 3:] *= -1
        return out


# --- the cell --------------------------------------------------------------------------------


def cabinets_from_config(path: Path = CONFIG) -> dict[str, dict]:
    """Each cabinet scene's frame, by component name, from the cell's config."""
    cfg = json.loads(Path(path).read_text())
    return {
        c["name"]: c["frame"] for c in cfg["components"] if c["model"] == "viam-labs:mujoco-sim:scene"
    }


def frame_pose(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """A config frame's (position mm, rotation matrix). Orientation must be ov_degrees."""
    t = frame.get("translation", {})
    p = np.array([t.get(axis, 0.0) for axis in "xyz"], dtype=float)
    o = frame.get("orientation")
    r = np.eye(3)
    if o:
        v = o["value"]
        r = ov_to_matrix(v["x"], v["y"], v["z"], v["th"])
    return p, r


def grasp_pose(frame: dict, drawer: int) -> tuple[np.ndarray, np.ndarray]:
    """The flange pose that grasps `drawer`'s handle on the cabinet at `frame`."""
    pc, rc = frame_pose(frame)
    local = np.array([HANDLE_OUT_MM + TCP_MM - GRASP_DEPTH_MM, 0.0, HANDLE_Z_MM[drawer]])
    return pc + rc @ local, rc @ R_GRASP_LOCAL


def handles(cabinets: dict[str, dict]) -> list[tuple[str, int]]:
    return [(name, i) for name in cabinets for i in range(len(HANDLE_Z_MM))]


def cell_scene(cabinets: dict[str, dict]) -> Scene:
    """The floor plus each cabinet's panels as oriented boxes named `<cabinet>/<part>`. `front`
    covers the closed drawer fronts: the gripper touches it at the grasp, so the contact phases
    skip the target's."""
    h = CAB_W_MM / 2
    parts = {
        "side_l": ([-CAB_D_MM, -h, 0], [0, -h + PANEL_MM, CAB_H_MM]),
        "side_r": ([-CAB_D_MM, h - PANEL_MM, 0], [0, h, CAB_H_MM]),
        "top": ([-CAB_D_MM, -h, CAB_H_MM - PANEL_MM], [0, h, CAB_H_MM]),
        "plinth": ([-CAB_D_MM, -h, 0], [0, h, PLINTH_MM]),
        "back": ([-CAB_D_MM, -h, 0], [-CAB_D_MM + PANEL_MM, h, CAB_H_MM]),
        "front": ([-PANEL_MM, -h, 0], [0, h, CAB_H_MM]),
    }
    boxes = [Box("floor", np.array([-2000.0, -2000.0, -50.0]), np.array([2000.0, 2000.0, 0.0]))]
    for name, frame in cabinets.items():
        p, r = frame_pose(frame)
        boxes += [
            Box(f"{name}/{part}", np.array(lo, float), np.array(hi, float), r, p)
            for part, (lo, hi) in parts.items()
        ]
    # The shoulder turns about the vertical over the base: only the floor is near it, by design.
    return Scene(boxes, skip_links=("base_link", "shoulder_link"))


# --- the demonstration -----------------------------------------------------------------------


def pose_row(p: np.ndarray, r: np.ndarray) -> list[float]:
    """[x, y, z (mm), oX, oY, oZ, theta (degrees)], as GetEndPosition gives it."""
    return [float(v) for v in p] + list(matrix_to_ov(r))


def drawer_goal(cabinet: str, drawer: int) -> dict:
    """The skill's goal for a drawer: its handle's pose in the cabinet's frame (o_z 1: the bar's own axes)."""
    return {"pose": {"x": HANDLE_OUT_MM, "y": 0.0, "z": HANDLE_Z_MM[drawer], "o_z": 1}, "frame": cabinet}


def start_pose(chain: Chain, offset_mm=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a demonstration starts: READY's flange moved by offset_mm, orientation kept.
    Returns (q, r, p): the joints (IK from READY_Q), flange rotation and position."""
    r0, p0 = chain.fk(READY_Q)
    if not any(offset_mm):
        return READY_Q, r0, p0
    p0 = p0 + np.asarray(offset_mm, dtype=float)
    q, ok = chain.ik(r0, p0, READY_Q)
    if not ok:
        raise SystemExit(f"no joint solution for a start offset of {list(offset_mm)} mm")
    return q, r0, p0


def scripted_recording(chain: Chain, cabinet: str, frame: dict, drawer: int, start_offset_mm=(0.0, 0.0, 0.0)) -> dict:
    """The demonstration record_demo.py plays, in its file format at 100 Hz:
    - reach: ready to the pre-grasp pose with a lift and a turn of the tool to level;
    - move-in: to the grasp;
    - pull: PULL_MM straight out;
    - retreat: RETREAT_MM further out.
    Each phase is a min-jerk move that starts and ends at rest."""
    gp, gr = grasp_pose(frame, drawer)
    into = gr[:, 2]
    q_start, r0, p0 = start_pose(chain, start_offset_mm)
    pre = gp - PREGRASP_MM * into
    pulled = gp - PULL_MM * into
    out = pulled - RETREAT_MM * into
    q0, q1 = pr.quaternion_from_matrix(r0), pr.quaternion_from_matrix(gr)
    s = min_jerk(round(REACH_S / DT_S) + 1)
    p = p0 + np.outer(s, pre - p0)
    p[:, 2] += DEMO_ARC_MM * np.sin(np.pi * s)
    segs = [(p, [pr.matrix_from_quaternion(pr.quaternion_slerp(q0, q1, si, shortest_path=True)) for si in s])]
    for a, b, dur in ((pre, gp, MOVE_IN_S), (gp, pulled, PULL_S), (pulled, out, RETREAT_S)):
        s = min_jerk(round(dur / DT_S) + 1)
        segs.append((a + np.outer(s, b - a), [gr] * len(s)))
    rows: list[list[float]] = []
    ts: list[float] = []
    marks: list[float] = []
    t0 = 0.0
    for k, (p, r) in enumerate(segs):
        for j in range(0 if k == 0 else 1, len(p)):  # phases share their end points
            rows.append(pose_row(p[j], r[j]))
            ts.append(round(t0 + j * DT_S, 6))
        t0 += (len(p) - 1) * DT_S
        marks.append(round(t0, 6))
    return {
        "cabinet": cabinet,
        "drawer": drawer,
        "t": ts,
        "pose": rows,
        "pregrasp_t": marks[0],
        "grasp_t": marks[1],
        "release_t": marks[2],
        "start_joints_deg": np.degrees(q_start).tolist(),
    }


def segment(rec: dict, t0: float, t1: float) -> Trajectory:
    """The recording between t0 and t1, resampled to DT_S from 0 s."""
    t = np.array(rec["t"])
    keep = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    src = t[keep] - t[keep][0]
    rows = np.array(rec["pose"])[keep]
    grid = np.arange(0.0, src[-1] + 1e-9, DT_S)
    p = np.column_stack([np.interp(grid, src, rows[:, k]) for k in range(3)])
    qs = [pr.quaternion_from_matrix(ov_to_matrix(*row[3:])) for row in rows]
    r = []
    for g in grid:
        i = int(min(max(np.searchsorted(src, g, side="right") - 1, 0), len(src) - 2))
        w = float(np.clip((g - src[i]) / (src[i + 1] - src[i]), 0.0, 1.0))
        r.append(pr.matrix_from_quaternion(pr.quaternion_slerp(qs[i], qs[i + 1], w, shortest_path=True)))
    return Trajectory(grid, p, r)


def load_demo(rec: dict) -> dict[str, Trajectory]:
    """The recording split into PHASES at its pre-grasp, grasp and release times."""
    marks = [rec["t"][0], rec["pregrasp_t"], rec["grasp_t"], rec["release_t"], rec["t"][-1]]
    return {ph: segment(rec, a, b) for ph, a, b in zip(PHASES, marks, marks[1:])}


# --- the skill -------------------------------------------------------------------------------


@dataclass
class Skill:
    reach: CartesianDMP
    demo: dict[str, Trajectory]
    demo_grasp: tuple[np.ndarray, np.ndarray]  # the flange's grasp pose at the demo handle


def fit(traj: Trajectory) -> CartesianDMP:
    dmp = CartesianDMP(execution_time=float(traj.t[-1]), dt=DT_S, n_weights_per_dim=N_WEIGHTS)
    dmp.imitate(traj.t, traj.pq())
    return dmp


def fit_skill(rec: dict, cabinets: dict[str, dict]) -> Skill:
    demo = load_demo(rec)
    return Skill(fit(demo["reach"]), demo, grasp_pose(cabinets[rec["cabinet"]], rec["drawer"]))


def rollout(dmp: CartesianDMP, start: tuple, goal: tuple) -> Trajectory:
    dmp.configure(start_y=to_pq(*start), goal_y=to_pq(*goal))
    t, y = dmp.open_loop()
    poses = [from_pq(row) for row in y]
    return Trajectory(t, np.array([p for p, _ in poses]), [r for _, r in poses])


def carry(traj: Trajectory, src: tuple, dst: tuple) -> Trajectory:
    """`traj` moved rigidly so that pose `src` lands on pose `dst`."""
    (p0, r0), (p1, r1) = src, dst
    rot = r1 @ r0.T
    return Trajectory(traj.t, (traj.p_mm - p0) @ rot.T + p1, [rot @ r for r in traj.r])


def plan_handle(skill: Skill, grasp: tuple[np.ndarray, np.ndarray]) -> dict[str, Trajectory]:
    """Each phase's flange path for the handle grasped at `grasp`."""
    tail = {ph: carry(skill.demo[ph], skill.demo_grasp, grasp) for ph in PHASES[1:]}
    start = skill.demo["reach"]
    first = tail["move_in"]
    reach = rollout(skill.reach, (start.p_mm[0], start.r[0]), (first.p_mm[0], first.r[0]))
    return {"reach": reach, **tail}


# --- joint plans and checks ------------------------------------------------------------------


@dataclass
class Plan:
    q: np.ndarray  # (n, dof) radians
    ik_ok: bool
    worst_ik_mm: float
    worst_ik_deg: float
    max_step_deg: float  # largest joint change between consecutive points: flips show up here
    in_limits: bool
    min_clearance_mm: dict[str, float] = field(default_factory=dict)

    @property
    def collision_free(self) -> bool:
        return all(c > 0.0 for c in self.min_clearance_mm.values())

    @property
    def ok(self) -> bool:
        return self.ik_ok and self.in_limits and self.collision_free and self.max_step_deg <= FLIP_STEP_DEG

    def summary(self) -> dict:
        closest = min(self.min_clearance_mm, key=self.min_clearance_mm.get)
        return {
            "ik_ok": self.ik_ok,
            "in_limits": self.in_limits,
            "worst_ik_mm": round(self.worst_ik_mm, 2),
            "max_step_deg": round(self.max_step_deg, 2),
            "closest": closest,
            "clearance_mm": round(self.min_clearance_mm[closest], 1),
        }


def plan_joints(
    chain: Chain, traj: Trajectory, q_start: np.ndarray, scene: Scene, skip: tuple[str, ...] = ()
) -> Plan:
    qs = []
    q = q_start.copy()
    ok_all = True
    worst_mm = worst_deg = 0.0
    for p, r in zip(traj.p_mm, traj.r):
        q, ok = chain.ik(r, p, q)
        ok_all &= ok
        r_fk, p_fk = chain.fk(q)
        worst_mm = max(worst_mm, float(np.linalg.norm(p_fk - p)))
        worst_deg = max(worst_deg, angle_between_deg(r, r_fk))
        qs.append(q.copy())
    qa = np.array(qs)
    clear: dict[str, float] = {}
    for qi in qa[:: max(1, len(qa) // 100)].tolist() + [qa[-1].tolist()]:
        for name, c in scene.clearances(chain, np.array(qi), skip).items():
            clear[name] = min(clear.get(name, np.inf), c)
    return Plan(
        q=qa,
        ik_ok=bool(ok_all),
        worst_ik_mm=worst_mm,
        worst_ik_deg=worst_deg,
        max_step_deg=float(np.degrees(np.abs(np.diff(np.vstack([q_start, qa]), axis=0)).max())),
        in_limits=all(chain.in_limits(qi) for qi in qa),
        min_clearance_mm=clear,
    )


def plan_phases(
    chain: Chain, trajs: dict[str, Trajectory], scene: Scene, cabinet: str, q_start: np.ndarray = READY_Q
) -> dict[str, Plan]:
    """Joint plans for each phase in order from q_start (ready), each seeded where the last ended."""
    plans: dict[str, Plan] = {}
    q = q_start
    for ph in PHASES:
        skip = (f"{cabinet}/front",) if ph in CONTACT_PHASES else ()
        plans[ph] = plan_joints(chain, trajs[ph], q, scene, skip)
        q = plans[ph].q[-1]
    return plans


def waypoints_deg(q: np.ndarray, stride: int = WAYPOINT_STRIDE) -> list[list[float]]:
    """Every stride-th point and the last, in degrees, dropping repeats (the recording's
    dwell while the gripper closes)."""
    idx = list(range(stride, len(q), stride))
    if not idx or idx[-1] != len(q) - 1:
        idx.append(len(q) - 1)
    out: list[np.ndarray] = []
    for row in np.degrees(q[idx]):
        if not out or np.abs(row - out[-1]).max() > 0.05:
            out.append(row)
    return [row.round(4).tolist() for row in out]


async def wait_holding(gripper, timeout_s: float = 3.0) -> bool:
    """After Grab (which returns at once): poll IsHoldingSomething until the jaw has closed on the
    handle."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if (await gripper.is_holding_something()).is_holding_something:
            return True
        await asyncio.sleep(0.05)
    return False


async def wait_released(gripper, timeout_s: float = 3.0) -> bool:
    """After Open (which returns at once): poll until the jaw is back within 10% of open."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        m = (await gripper.is_holding_something()).meta
        if abs(float(m["jaw"]) - float(m["open"])) <= 0.1 * abs(float(m["closed"]) - float(m["open"])):
            return True
        await asyncio.sleep(0.05)
    return False


def shape_error_mm(demo: Trajectory, traj: Trajectory) -> float:
    """RMS distance (mm) between the rollout and the demo after the best similarity transform
    (rotation, uniform scale, translation) of the rollout onto the demo: how far the path's shape,
    not its placement or size, moved. Reported at the demo's scale."""
    n = min(len(demo.p_mm), len(traj.p_mm))
    x = traj.p_mm[:n] - traj.p_mm[:n].mean(0)
    y = demo.p_mm[:n] - demo.p_mm[:n].mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    d = np.sign(np.linalg.det(u @ vt))
    dm = np.diag([1.0, 1.0, d])
    rot = u @ dm @ vt
    scale = (s * np.diag(dm)).sum() / (x**2).sum()
    aligned = scale * x @ rot
    return float(np.sqrt(((aligned - y) ** 2).sum(1).mean()))
