"""Forward and inverse kinematics for an SVA kinematics file, in Viam's units and conventions.

Everything here is millimetres and Viam orientation vectors, so a pose computed here compares
directly with the arm's GetEndPosition. Joint values are radians internally; the arm API takes
degrees, so convert at the edge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
UR5E_KINEMATICS = REPO / "assets" / "universal_robots_ur5e" / "ur5e_kinematics.json"


# --- rotations -------------------------------------------------------------------------------


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def axis_angle(axis: np.ndarray, a: float) -> np.ndarray:
    """Rodrigues: rotation of `a` radians about unit `axis`."""
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * k + (1.0 - np.cos(a)) * (k @ k)


def ov_to_matrix(ox: float, oy: float, oz: float, theta_deg: float) -> np.ndarray:
    """Viam orientation vector (degrees) to a rotation matrix.

    Same as RDK's OrientationVector.ToQuat: R = Rz(lon) Ry(lat) Rz(theta), where (ox, oy, oz) is
    the frame's z axis, lat = acos(oz) and lon = atan2(oy, ox) (0 when z is vertical).
    """
    n = np.linalg.norm([ox, oy, oz])
    ox, oy, oz = ox / n, oy / n, oz / n
    lat = np.arccos(np.clip(oz, -1.0, 1.0))
    lon = np.arctan2(oy, ox) if 1.0 - abs(oz) > 1e-4 else 0.0
    return rot_z(lon) @ rot_y(lat) @ rot_z(np.radians(theta_deg))


def matrix_to_ov(r: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix to a Viam orientation vector (ox, oy, oz, theta in degrees)."""
    ox, oy, oz = r[:, 2]
    lat = np.arccos(np.clip(oz, -1.0, 1.0))
    lon = np.arctan2(oy, ox) if 1.0 - abs(oz) > 1e-4 else 0.0
    m = rot_y(lat).T @ rot_z(lon).T @ r
    theta = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    return float(ox), float(oy), float(oz), float(theta)


def rotation_error(r_target: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Rotation vector (radians, world frame) that takes r to r_target."""
    d = r_target @ r.T
    cos = np.clip((np.trace(d) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        # 180 degrees: axis from the symmetric part
        w, v = np.linalg.eigh((d + d.T) / 2.0)
        return v[:, np.argmax(w)] * angle
    vec = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
    return vec / (2.0 * np.sin(angle)) * angle


def angle_between_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(rotation_error(r1, r2))))


# --- kinematic chain -------------------------------------------------------------------------


@dataclass
class Capsule:
    """A link's collision capsule in the link frame: two end points (mm) and a radius (mm)."""

    a: np.ndarray
    b: np.ndarray
    r: float


@dataclass
class Link:
    name: str
    translation: np.ndarray  # mm, in the parent joint's frame
    rotation: np.ndarray
    capsule: Capsule | None


@dataclass
class Joint:
    name: str
    axis: np.ndarray
    lo: float  # radians
    hi: float


class Chain:
    """A serial chain from an SVA kinematics file: link, joint, link, joint, ..., link."""

    def __init__(self, path: Path = UR5E_KINEMATICS):
        spec = json.loads(Path(path).read_text())
        links = {link["id"]: link for link in spec["links"]}
        joints = {joint["id"]: joint for joint in spec["joints"]}
        # Walk from the link whose parent is world.
        order: list[dict] = []
        cur = next(link for link in spec["links"] if link["parent"] == "world")
        order.append(cur)
        while True:
            j = next((jt for jt in joints.values() if jt["parent"] == cur["id"]), None)
            if j is None:
                break
            order.append(j)
            cur = next(link for link in links.values() if link["parent"] == j["id"])
            order.append(cur)
        self.links: list[Link] = [self._link(item) for item in order[0::2]]
        self.joints: list[Joint] = [
            Joint(
                j["id"],
                np.array([j["axis"]["x"], j["axis"]["y"], j["axis"]["z"]], dtype=float),
                np.radians(j["min"]),
                np.radians(j["max"]),
            )
            for j in order[1::2]
        ]
        self.dof = len(self.joints)

    @staticmethod
    def _link(item: dict) -> Link:
        t = item["translation"]
        trans = np.array([t["x"], t["y"], t["z"]], dtype=float)
        rot = np.eye(3)
        o = item.get("orientation")
        if o:
            v = o["value"]
            rot = ov_to_matrix(v["x"], v["y"], v["z"], v["th"])
        cap = None
        g = item.get("geometry")
        if g and "r" in g:
            gt = g.get("translation", {})
            center = np.array([gt.get("x", 0), gt.get("y", 0), gt.get("z", 0)], dtype=float)
            gr = np.eye(3)
            if "orientation" in g:
                v = g["orientation"]["value"]
                gr = ov_to_matrix(v["x"], v["y"], v["z"], v["th"])
            half = max(g.get("l", 2 * g["r"]) / 2.0 - g["r"], 0.0)
            axis = gr[:, 2] * half
            cap = Capsule(center - axis, center + axis, float(g["r"]))
        return Link(item["id"], trans, rot, cap)

    def frames(self, q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """World pose (R, p) of each link frame, base first; the last is the end effector."""
        r, p = np.eye(3), np.zeros(3)
        out = []
        for i, link in enumerate(self.links):
            p = p + r @ link.translation
            r = r @ link.rotation
            out.append((r.copy(), p.copy()))
            if i < self.dof:
                r = r @ axis_angle(self.joints[i].axis, q[i])
        return out

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.frames(q)[-1]

    def in_limits(self, q: np.ndarray) -> bool:
        return all(j.lo <= qi <= j.hi for j, qi in zip(self.joints, q))

    def jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """6 x dof: rows are position (mm/rad) then rotation (rad/rad), world frame."""
        r0, p0 = self.fk(q)
        jac = np.zeros((6, self.dof))
        for i in range(self.dof):
            dq = q.copy()
            dq[i] += eps
            r1, p1 = self.fk(dq)
            jac[:3, i] = (p1 - p0) / eps
            jac[3:, i] = rotation_error(r1, r0) / eps
        return jac

    def ik(
        self,
        r_target: np.ndarray,
        p_target: np.ndarray,
        seed: np.ndarray,
        tol_mm: float = 0.01,
        tol_rad: float = 1e-5,
        iters: int = 200,
        damping: float = 1e-2,
    ) -> tuple[np.ndarray, bool]:
        """Damped least squares from `seed`. Seeding with the previous waypoint keeps the arm in
        the same configuration (no elbow or wrist flips) along a path."""
        q = seed.astype(float).copy()
        w = np.array([1.0, 1.0, 1.0, 300.0, 300.0, 300.0])  # weigh 1 rad like 300 mm
        for _ in range(iters):
            r, p = self.fk(q)
            ep = p_target - p
            er = rotation_error(r_target, r)
            if np.linalg.norm(ep) < tol_mm and np.linalg.norm(er) < tol_rad:
                return q, True
            jac = self.jacobian(q) * w[:, None]
            e = np.concatenate([ep, er]) * w
            jjt = jac @ jac.T + (damping**2) * np.eye(6)
            step = jac.T @ np.linalg.solve(jjt, e)
            n = np.linalg.norm(step)
            if n > 0.2:
                step *= 0.2 / n
            q = q + step
        return q, False


# --- collision -------------------------------------------------------------------------------


@dataclass
class Box:
    """An oriented box: `lo`..`hi` (mm) in its own frame, which sits at rotation `r`, origin `p`."""

    name: str
    lo: np.ndarray
    hi: np.ndarray
    r: np.ndarray = field(default_factory=lambda: np.eye(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))


def _segment_box_distance(a: np.ndarray, b: np.ndarray, box: Box, samples: int = 24) -> float:
    """Approximate distance from segment ab to a box (0 when inside)."""
    best = np.inf
    for t in np.linspace(0.0, 1.0, samples):
        x = box.r.T @ (a + t * (b - a) - box.p)
        d = np.maximum(np.maximum(box.lo - x, 0.0), x - box.hi)
        best = min(best, float(np.linalg.norm(d)))
    return best


@dataclass
class Scene:
    """What the arm must not touch, plus the gripper as a capsule hanging off the flange."""

    boxes: list[Box]
    gripper_length_mm: float = 175.0
    gripper_radius_mm: float = 50.0
    skip_links: tuple[str, ...] = ("base_link",)  # the base sits on the floor by design

    def clearances(self, chain: Chain, q: np.ndarray, skip: tuple[str, ...] = ()) -> dict[str, float]:
        """Smallest surface clearance (mm) from each obstacle not in `skip`, over every link and
        the gripper."""
        frames = chain.frames(q)
        caps: list[tuple[np.ndarray, np.ndarray, float]] = []
        starts = [(np.eye(3), np.zeros(3))]
        for i, (r, p) in enumerate(frames[:-1]):
            starts.append((r @ axis_angle(chain.joints[i].axis, q[i]), p))
        for (r, p), link in zip(starts, chain.links):
            if link.capsule is None or link.name in self.skip_links:
                continue
            c = link.capsule
            caps.append((p + r @ c.a, p + r @ c.b, c.r))
        r_ee, p_ee = frames[-1]
        tip = p_ee + r_ee[:, 2] * self.gripper_length_mm
        caps.append((p_ee, tip, self.gripper_radius_mm))
        out = {}
        for box in (b for b in self.boxes if b.name not in skip):
            out[box.name] = min(_segment_box_distance(a, b, box) - rad for a, b, rad in caps)
        return out
