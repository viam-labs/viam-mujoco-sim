"""Wipe a rectangle of any size from one recorded 4-lane zigzag.

The demo (record_wipe.py) wipes a 200 x 200 mm patch. Its pressed segment is fitted in the patch
frame (origin at the patch's start corner at the pressed flange height, x along the lanes, y
between them) with movement_primitives' DMP. That DMP (Pastor 2009) does not scale its learned
shape by goal - start, and a 4-lane zigzag ends on the side it started, so moving the goal would
not stretch it: rollout() scales the forcing weights, start and goal per axis by patch / demo size
by hand, and the duration by path length. That is the same as resizing the demo; what the DMP adds
is one smooth, timed path with no stops.

Positions are mm and orientations rotation matrices, as in kinematics.py and dmp_skill.py.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytransform3d.rotations as pr
from movement_primitives.dmp import DMP

import dmp_skill as d
from kinematics import Box, Chain, Scene

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "wipe.json"
DEMO_FILE = HERE / "demo_wipe.json"

CELL_MM = 20.0
GRID_COLS, GRID_ROWS = 20, 18  # x (along the lanes) by y
LANES = 4
DEMO_W_MM = DEMO_H_MM = 200.0
PAD_ACROSS_MM = 100.0  # the pad's long side, across the lanes
WIPER_TCP_MM = 70.0  # flange to the retracted pad face: the wiper frame's z in wipe.json
# The commanded press. The sim UR5e gives 4-8 mm under the pad's push (stiffer near the base), so a
# 15 mm press leaves the pad compressed about 5-9 mm, inside COMPRESSION_MM; 10 mm left it near 2.
TRAVEL_MM, PRESS_MM = 20.0, 15.0
FLANGE_ABOVE_MM = WIPER_TCP_MM + TRAVEL_MM - PRESS_MM  # pressed flange above the surface: 75
HOVER_MM = 50.0
SPEED_MM_S = 100.0
SMOOTH_S = 0.1  # the demo's corners are rounded over this window
# the demo speeds up from rest and slows to rest over this; a DMP can't start at full speed
RAMP_S = 0.5
APPROACH_S, PRESS_S = 3.0, 1.0
N_WEIGHTS = 50
# The module's MoveThroughJointPositions sends one waypoint per 20 ms sim tick at least (arm.py
# _densify, capped by max_joint_deg_s), ignoring the waypoints' spacing: so send every 20 ms point,
# or the wipe plays faster than planned. The drawer example's 0.1 s stride is kept for approach.
PLAYBACK_STRIDE = round(0.02 / d.DT_S)
TOUCH_N = 0.3  # about half the force on each contact of a pressed pad box
COMPRESSION_MM = (3.0, 17.0)  # contact held while the pad's compression stays in this band
STOP_MM_S = 5.0
# Tool z down; the pad's long side (tool x) along world y, across the lanes.
R_TOOL = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
PATCHES = (
    (120, 120),
    (200, 200),
    (300, 200),
    (400, 200),
    (200, 300),
    (300, 300),
    (400, 360),
    (200, 360),
)


def wipe_goal() -> dict:
    """The skill's goal: the table frame's origin, the grid corner on the surface."""
    return {"pose": {"x": 0, "y": 0, "z": 0, "o_z": 1}, "frame": "table"}


def table_origin(path: Path = CONFIG) -> np.ndarray:
    """The table scene's frame translation (mm): the grid's outer corner on the surface."""
    cfg = json.loads(Path(path).read_text())
    frame = next(c["frame"] for c in cfg["components"] if c["name"] == "table")
    assert "orientation" not in frame, "the wipe assumes a world-aligned table"
    t = frame["translation"]
    return np.array([t["x"], t["y"], t["z"]], dtype=float)


def patch_to_world(p: np.ndarray) -> np.ndarray:
    """Patch-frame flange positions (n, 3) to world."""
    return p + table_origin() + [0.0, 0.0, FLANGE_ABOVE_MM]


def corners(w: float, h: float) -> np.ndarray:
    """The 4-lane zigzag's 8 corners (x along the lanes)."""
    pts = []
    for i, y in enumerate(np.linspace(0.0, h, LANES)):
        a, b = (0.0, w) if i % 2 == 0 else (w, 0.0)
        pts += [(a, y), (b, y)]
    return np.array(pts)


def path_length(w: float, h: float) -> float:
    return LANES * w + h


def zigzag(w: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """The zigzag at SPEED_MM_S, ramping from and to rest over RAMP_S, corners rounded over
    SMOOTH_S: (t (n,), p (n, 2))."""
    c = corners(w, h)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    total = cum[-1] / SPEED_MM_S + RAMP_S  # the two ramps together lose RAMP_S of full-speed travel
    n = round(total / d.DT_S) + 1
    t = np.arange(n) * d.DT_S
    v = SPEED_MM_S * np.minimum(1.0, np.minimum(t, total - t) / RAMP_S).clip(0.0)
    s = np.r_[0.0, np.cumsum((v[1:] + v[:-1]) / 2 * d.DT_S)]
    s *= cum[-1] / s[-1]
    p = np.column_stack([np.interp(s, cum, c[:, 0]), np.interp(s, cum, c[:, 1])])
    k = int(SMOOTH_S / d.DT_S) | 1
    padded = np.pad(p, ((k // 2, k // 2), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    p = np.column_stack([np.convolve(padded[:, i], kernel, "valid") for i in range(2)])
    return t, p


def approach_and_press(chain: Chain) -> tuple[d.Trajectory, d.Trajectory]:
    """Ready to HOVER_MM above the start corner (min-jerk, tool turned to R_TOOL), then straight down
    to the pressed start."""
    r0, p0 = chain.fk(d.READY_Q)
    start = patch_to_world(np.zeros((1, 3)))[0]
    hover = start + [0.0, 0.0, HOVER_MM]
    q0, q1 = pr.quaternion_from_matrix(r0), pr.quaternion_from_matrix(R_TOOL)
    s = d.min_jerk(round(APPROACH_S / d.DT_S) + 1)
    approach = d.Trajectory(
        np.arange(len(s)) * d.DT_S,
        p0 + np.outer(s, hover - p0),
        [
            pr.matrix_from_quaternion(pr.quaternion_slerp(q0, q1, si, shortest_path=True))
            for si in s
        ],
    )
    s = d.min_jerk(round(PRESS_S / d.DT_S) + 1)
    press = d.Trajectory(
        np.arange(len(s)) * d.DT_S, hover + np.outer(s, start - hover), [R_TOOL] * len(s)
    )
    return approach, press


def scripted_recording(chain: Chain, w: float = DEMO_W_MM, h: float = DEMO_H_MM) -> dict:
    """The demonstration record_wipe.py plays, in its file format at 100 Hz: approach, press, then
    the w x h zigzag pressed (200 x 200 by default). Marks where the wipe starts and ends."""
    approach, press = approach_and_press(chain)
    _, p2 = zigzag(w, h)
    wipe = patch_to_world(np.column_stack([p2, np.zeros(len(p2))]))
    segs = [(approach.p_mm, approach.r), (press.p_mm, press.r), (wipe, [R_TOOL] * len(wipe))]
    rows, ts, marks, t0 = [], [], [], 0.0
    for k, (p, r) in enumerate(segs):
        for j in range(0 if k == 0 else 1, len(p)):
            rows.append(d.pose_row(p[j], r[j]))
            ts.append(round(t0 + j * d.DT_S, 6))
        t0 += (len(p) - 1) * d.DT_S
        marks.append(round(t0, 6))
    return {
        "t": ts,
        "pose": rows,
        "wipe_start_t": marks[1],
        "wipe_end_t": marks[2],
        "start_joints_deg": np.degrees(d.READY_Q).tolist(),
    }


def load_wipe(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    """The recording's pressed segment in the patch frame: (t from 0 (n,), p (n, 3) mm).

    z is set to 0, the commanded pressed height. The recording measures where the flange was, and
    the pad's 30-40 N push lifts the arm about 6 mm on the sim; fitting that would command the
    flange 6 mm higher, where the same push lifts it again and the pad barely touches."""
    seg = d.segment(rec, rec["wipe_start_t"], rec["wipe_end_t"])
    p = seg.p_mm - patch_to_world(np.zeros((1, 3)))[0]
    p[:, 2] = 0.0
    return seg.t, p


# --- the skill -------------------------------------------------------------------------------


@dataclass
class WipeSkill:
    dmp: DMP
    start: np.ndarray  # patch frame, mm
    goal: np.ndarray
    duration_s: float


def fit(t: np.ndarray, p: np.ndarray) -> WipeSkill:
    dmp = DMP(n_dims=3, execution_time=float(t[-1]), dt=d.DT_S, n_weights_per_dim=N_WEIGHTS)
    dmp.imitate(t, p)
    return WipeSkill(dmp, p[0].copy(), p[-1].copy(), float(t[-1]))


def rollout(skill: WipeSkill, w: float, h: float, duration_s: float | None = None) -> np.ndarray:
    """The wipe for a w x h patch, in the patch frame (n, 3), at d.DT_S. Weights, start and goal are
    scaled per axis by hand (see the module docstring); the duration follows the total path length
    unless given. x and y scale separately, so the speed isn't constant: on 400 x 200 the lanes run
    at about 111 mm/s and the steps between them at about 56 mm/s."""
    s = np.array([w / DEMO_W_MM, h / DEMO_H_MM, 1.0])
    dmp = copy.deepcopy(skill.dmp)
    if duration_s is None:
        duration_s = skill.duration_s * path_length(w, h) / path_length(DEMO_W_MM, DEMO_H_MM)
    dmp.execution_time_ = duration_s  # its setter rebuilds the forcing term and keeps the weights
    dmp.forcing_term.weights_ *= s[:, None]
    dmp.configure(start_y=skill.start * s, goal_y=skill.goal * s)
    _, y = dmp.open_loop()
    return y


def cell_scene() -> Scene:
    """The floor and the table (top and pedestal as one box from the floor to the surface). The
    wiper is the scene's gripper capsule: 20 mm long, 50 mm radius, the housing and the pad's width;
    pressed, its end is 5 mm above the surface. The pad itself touches the table by design."""
    o = table_origin()
    m = 50.0
    table = Box(
        "table", o + [-m, -m, -o[2]], o + [GRID_COLS * CELL_MM + m, GRID_ROWS * CELL_MM + m, 0.0]
    )
    floor = Box("floor", np.array([-2000.0, -2000.0, -50.0]), np.array([2000.0, 2000.0, 0.0]))
    return Scene(
        [floor, table],
        gripper_length_mm=20.0,
        gripper_radius_mm=50.0,
        skip_links=("base_link", "shoulder_link"),
    )


def plan_patch(
    chain: Chain, skill: WipeSkill, scene: Scene, w: float, h: float
) -> dict[str, d.Plan]:
    """Joint plans from ready: approach, press, wipe; each seeded where the last ended."""
    approach, press = approach_and_press(chain)
    y = rollout(skill, w, h)
    wipe = d.Trajectory(np.arange(len(y)) * d.DT_S, patch_to_world(y), [R_TOOL] * len(y))
    plans, q = {}, d.READY_Q
    for name, traj in (("approach", approach), ("press", press), ("wipe", wipe)):
        plans[name] = d.plan_joints(chain, traj, q, scene)
        q = plans[name].q[-1]
    return plans


# --- scoring ---------------------------------------------------------------------------------


def patch_cells(w: float, h: float) -> set[str]:
    """The grid cells whose centres lie in the w x h patch at the grid's corner."""
    return {
        f"cell_{r}_{c}"
        for r in range(GRID_ROWS)
        for c in range(GRID_COLS)
        if (c + 0.5) * CELL_MM < w and (r + 0.5) * CELL_MM < h
    }


def touched(readings: dict[str, float]) -> set[str]:
    return {name for name, v in readings.items() if float(v) > TOUCH_N}


def coverage(touched_cells: set[str], w: float, h: float) -> tuple[float, int]:
    """(% of the patch's cells touched, cells touched outside it)."""
    inside = patch_cells(w, h)
    assert inside, "patch smaller than one cell"
    return 100.0 * len(touched_cells & inside) / len(inside), len(touched_cells - inside)


def count_stops(t: np.ndarray, p: np.ndarray) -> int:
    """Times the flange speed fell below STOP_MM_S between moving and moving again; leading and
    trailing rest are ignored. Speed over 0.1 s windows, so 50 Hz sampling jitter doesn't count."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    t, i = np.unique(t, return_index=True)  # sorted, no repeated timestamps
    p = p[i]
    if len(t) < 2:
        return 0
    lag = max(1, round(0.1 / np.median(np.diff(t))))
    if len(t) < lag + 1:
        return 0
    v = np.linalg.norm(p[lag:] - p[:-lag], axis=1) / (t[lag:] - t[:-lag])
    moving = v >= STOP_MM_S
    if not moving.any():
        return 0
    first, last = np.argmax(moving), len(moving) - 1 - np.argmax(moving[::-1])
    inner = moving[first : last + 1]
    return int(np.sum(inner[:-1] & ~inner[1:]))


# The final corner's deceleration and the post-wipe settle (a few mm sideways and down as the pad lifts)
# both lie within this distance of where the flange comes to rest. The trim is measured from the settled
# end point, so it tolerates settles up to ~10 mm; the blind spot is somewhat under the last 10 mm of
# path, where a real stop goes uncounted.
SETTLE_MM = 10.0


def wipe_window(p: np.ndarray, start_xy, touch_z: float, away_mm: float = 5.0) -> tuple[int, int] | None:
    """(first, last) sample indices of the wipe within one run of approach, press, wipe and lift: from
    the first sample below touch_z that is more than away_mm (in xy) from the start corner, to the
    last sample below touch_z, walked back past the final SETTLE_MM. The descent at the corner and the
    rise and settle after the wipe are outside."""
    p = np.asarray(p, float)
    low = p[:, 2] < touch_z
    away = np.linalg.norm(p[:, :2] - np.asarray(start_xy, float), axis=1) > away_mm
    hit = np.flatnonzero(low & away)
    if not len(hit):
        return None
    end = int(np.flatnonzero(low)[-1])
    last = end
    while last > hit[0] and np.linalg.norm(p[last] - p[end]) < SETTLE_MM:
        last -= 1
    return int(hit[0]), last


async def wait_jaw(gripper, end: str, timeout_s: float = 3.0) -> bool:
    """After Grab or Open (which return at once): poll until the pad is within 1 mm of `end`
    ("open" or "closed")."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        m = (await gripper.is_holding_something()).meta
        if abs(float(m["jaw"]) - float(m[end])) <= 0.001:
            return True
        await asyncio.sleep(0.05)
    return False


def compression_mm(meta: dict) -> float:
    return (float(meta["closed"]) - float(meta["jaw"])) * 1000.0
