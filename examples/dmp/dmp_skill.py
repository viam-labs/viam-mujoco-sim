"""A Cartesian dynamic motion primitive (DMP) for the UR5e flange: demo, fit, rollout, IK, checks.

Positions are millimetres and orientations rotation matrices at the API boundary, the same as
kinematics.py. Inside the DMP, positions are metres and orientations unit quaternions (w, x, y, z),
which is what movement_primitives expects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytransform3d.rotations as pr
from movement_primitives.dmp import CartesianDMP

from kinematics import Chain, Scene, angle_between_deg, dmp_cell_scene, ov_to_matrix

EXECUTION_TIME_S = 4.0
DT_S = 0.01
N_WEIGHTS = 25

# The demonstration: a pick-style transfer that lifts over the middle of the table, with a sideways
# S in x and a 45 degree turn of the wrist, tool pointing down throughout. It starts and ends at
# rest, like a recorded hand-guided move.
DEMO_START_MM = np.array([300.0, 350.0, 400.0])
DEMO_GOAL_MM = np.array([550.0, -100.0, 280.0])
DEMO_LIFT_MM = 180.0
DEMO_S_CURVE_MM = 60.0
DEMO_START_R = ov_to_matrix(0, 0, -1, 180.0)
DEMO_GOAL_R = ov_to_matrix(0, 0, -1, 135.0)
HOME_Q = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])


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
        return np.array([to_pq(p, r) for p, r in zip(self.p_mm, self.r)])


def scripted_demo() -> Trajectory:
    n = round(EXECUTION_TIME_S / DT_S) + 1
    s = min_jerk(n)
    p = DEMO_START_MM + np.outer(s, DEMO_GOAL_MM - DEMO_START_MM)
    p[:, 2] += DEMO_LIFT_MM * np.sin(np.pi * s)
    p[:, 0] += DEMO_S_CURVE_MM * np.sin(2 * np.pi * s)
    q0 = pr.quaternion_from_matrix(DEMO_START_R)
    q1 = pr.quaternion_from_matrix(DEMO_GOAL_R)
    r = [pr.matrix_from_quaternion(pr.quaternion_slerp(q0, q1, si)) for si in s]
    return Trajectory(np.linspace(0.0, EXECUTION_TIME_S, n), p, r)


def fit(demo: Trajectory) -> CartesianDMP:
    dmp = CartesianDMP(execution_time=EXECUTION_TIME_S, dt=DT_S, n_weights_per_dim=N_WEIGHTS)
    dmp.imitate(demo.t, demo.pq())
    return dmp


def rollout(
    dmp: CartesianDMP,
    goal_p_mm: np.ndarray,
    goal_r: np.ndarray,
    start_p_mm: np.ndarray = DEMO_START_MM,
    start_r: np.ndarray = DEMO_START_R,
) -> Trajectory:
    dmp.configure(start_y=to_pq(start_p_mm, start_r), goal_y=to_pq(goal_p_mm, goal_r))
    t, y = dmp.open_loop()
    poses = [from_pq(row) for row in y]
    return Trajectory(t, np.array([p for p, _ in poses]), [r for _, r in poses])


# --- joint plan and checks -------------------------------------------------------------------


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


def solve_start(chain: Chain, p_mm: np.ndarray, r: np.ndarray, seed: np.ndarray = HOME_Q):
    q, ok = chain.ik(r, p_mm, seed, iters=500)
    if not ok:
        raise RuntimeError("no IK solution for the start pose")
    return q


def plan_joints(
    chain: Chain, traj: Trajectory, q_start: np.ndarray, scene: Scene | None = None
) -> Plan:
    scene = scene or dmp_cell_scene()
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
        for name, c in scene.clearances(chain, np.array(qi)).items():
            clear[name] = min(clear.get(name, np.inf), c)
    return Plan(
        q=qa,
        ik_ok=bool(ok_all),
        worst_ik_mm=worst_mm,
        worst_ik_deg=worst_deg,
        max_step_deg=float(np.degrees(np.abs(np.diff(qa, axis=0)).max())),
        in_limits=all(chain.in_limits(qi) for qi in qa),
        min_clearance_mm=clear,
    )


# --- goals and shape -------------------------------------------------------------------------


@dataclass
class Goal:
    index: int
    p_mm: np.ndarray
    r: np.ndarray
    offset_mm: float  # distance from the demo's goal


def sample_goals(
    n: int = 20,
    seed: int = 7,
    radius_mm: tuple[float, float] = (30.0, 300.0),
    dz_mm: float = 80.0,
    yaw_deg: float = 45.0,
    tilt_deg: float = 15.0,
    min_z_mm: float = 230.0,
) -> list[Goal]:
    """Goals around the demo's goal: a random direction in the table plane at a radius drawn
    uniformly from `radius_mm`, a height change, a wrist turn and a tilt off vertical. Goals whose
    flange sits below `min_z_mm` (gripper fingertips near the table) are redrawn."""
    rng = np.random.default_rng(seed)
    goals: list[Goal] = []
    while len(goals) < n:
        a = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(*radius_mm)
        p = DEMO_GOAL_MM + np.array([rad * np.cos(a), rad * np.sin(a), rng.uniform(-dz_mm, dz_mm)])
        if p[2] < min_z_mm:
            continue
        yaw = np.radians(rng.uniform(-yaw_deg, yaw_deg))
        tilt_axis = rng.uniform(0, 2 * np.pi)
        tilt = np.radians(rng.uniform(0, tilt_deg))
        axis = np.array([np.cos(tilt_axis), np.sin(tilt_axis), 0.0])
        r = pr.matrix_from_axis_angle(np.r_[axis, tilt]) @ DEMO_GOAL_R @ pr.active_matrix_from_angle(
            2, yaw
        )
        goals.append(Goal(len(goals), p, r, float(np.linalg.norm(p - DEMO_GOAL_MM))))
    return goals


def shape_error_mm(demo: Trajectory, traj: Trajectory) -> float:
    """RMS distance (mm) between the rollout and the demo after the best similarity transform
    (rotation, uniform scale, translation) of the rollout onto the demo: how far the path's shape,
    not its placement or size, moved. Reported at the demo's scale."""
    x = traj.p_mm - traj.p_mm.mean(0)
    y = demo.p_mm - demo.p_mm.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    d = np.sign(np.linalg.det(u @ vt))
    dm = np.diag([1.0, 1.0, d])
    rot = u @ dm @ vt
    scale = (s * np.diag(dm)).sum() / (x**2).sum()
    aligned = scale * x @ rot
    return float(np.sqrt(((aligned - y) ** 2).sum(1).mean()))
