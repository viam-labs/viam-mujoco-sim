"""Shared by expert.py and eval.py: the handover's geometry, the expert's timeline, and the success check.

World frame, mm. The bar lies along x; each gripper, pointing straight down, holds one end END_MM from its center:
the left takes it from the table to the handoff point, the right takes it from there to the target."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

TASK = "hand the bar from the left arm to the right arm"
BAR = "bar"
BAR_LEN_MM, BAR_W_MM = 240.0, 30.0
END_MM = 90.0  # each gripper grasps this far from the bar's center, along x (the planner counts the two grippers as colliding closer than ~165 mm apart)
START_X_MM = (-200.0, -130.0)  # the left tool, END_MM further left, must stay reachable (x >= -290)
START_Y_MM = (-40.0, 80.0)
HANDOFF_MM = (0.0, 20.0, 180.0)  # tool point while the bar changes hands (the bar center sits ~10 mm lower)
TARGET_MM = (150.0, 20.0)  # bar center on the table at the end; the right tool, END_MM further right, must stay reachable (x <= 240)
TABLE_TOP_MM = 2.0  # the table's top face, a hair above the floor plane so the two don't z-fight
GRASP_Z_MM = 25.0 + TABLE_TOP_MM  # tool point height to grasp at (aloha_handover.py's 25 above a table at 0)
ABOVE_MM = 100.0  # approach and retreat height
HANDOFF_ABOVE_MM = 50.0  # the same at the handoff: the arms can't hold the tool pointing down 100 mm higher there
SPEED_MM_S = 80.0  # teleop tracks about this fast; 150 left the arm 100+ mm behind and the jaws closed in the air
SETTLE_S = 2.0  # before a grab or an open: teleop converges on a low pose slowly
CLOSE_S = 1.5  # a grab or an open, then let the jaws settle
OVERLAP_S = 5.0  # the right arm is moving at least this long before the left reaches the handoff (from home it first swings the tool down)
WARMUP_S = 3.0  # the left arm waits this long above the bar: from home the tool swings down, which teleop does slowly
TOLERANCE_MM = 40.0
TIME_LIMIT_S = 43.0  # eval's per-episode limit: 1.5x the expert's 28.2 s, rounded up
TRAIN_SEEDS = "0-149"
EVAL_SEEDS = "1000-1029"

Point = tuple[float, float, float]


def seeds(spec: str) -> range:
    """'0-149' -> range(0, 150); '7' -> range(7, 8)."""
    first, _, last = spec.partition("-")
    return range(int(first), int(last or first) + 1)


def bar_start(seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    return rng.uniform(*START_X_MM), rng.uniform(*START_Y_MM)


@dataclass
class Track:
    """One arm's script: (time s, tool point, grip 0 open / 1 closed) knots, position linear between knots, the
    grip a step at its knot."""

    knots: list[tuple[float, Point, float]]

    @property
    def t(self) -> float:
        return self.knots[-1][0]

    @property
    def at(self) -> Point:
        return self.knots[-1][1]

    def move(self, p: Point) -> "Track":
        self.knots.append((self.t + math.dist(self.at, p) / SPEED_MM_S, p, self.knots[-1][2]))
        return self

    def hold_until(self, t: float) -> "Track":
        if t > self.t:
            self.knots.append((t, self.at, self.knots[-1][2]))
        return self

    def set_grip(self, grip: float) -> "Track":
        self.hold_until(self.t + SETTLE_S)
        self.knots.append((self.t, self.at, grip))
        return self.hold_until(self.t + CLOSE_S)

    def sample(self, t: float) -> tuple[Point, float]:
        prev = self.knots[0]
        if t <= prev[0]:
            return prev[1], prev[2]
        for knot in self.knots:
            if knot[0] <= t:
                prev = knot
                continue
            f = (t - prev[0]) / (knot[0] - prev[0])
            return tuple(a + f * (b - a) for a, b in zip(prev[1], knot[1])), prev[2]
        return prev[1], prev[2]


def plan(seed: int, left_home: Point, right_home: Point) -> tuple[Track, Track]:
    """Both arms' scripts for one episode, from their tool points at the start."""
    bx, by = bar_start(seed)
    hx, hy, hz = HANDOFF_MM
    tx, ty = TARGET_MM

    left = Track([(0.0, left_home, 0.0)])
    left.move((bx - END_MM, by, GRASP_Z_MM + ABOVE_MM)).hold_until(WARMUP_S).move((bx - END_MM, by, GRASP_Z_MM)).set_grip(1.0)
    left.move((bx - END_MM, by, hz)).move((hx - END_MM, hy, hz))
    left_arrives = left.t

    right = Track([(0.0, right_home, 0.0)])
    above = (hx + END_MM, hy, hz + HANDOFF_ABOVE_MM)
    travel = math.dist(right_home, above) / SPEED_MM_S
    right.hold_until(max(0.0, left_arrives - max(travel, OVERLAP_S)))
    right.move(above).hold_until(left_arrives).move((hx + END_MM, hy, hz)).set_grip(1.0)

    left.hold_until(right.t).set_grip(0.0)
    left_open = left.t
    left.move((hx - END_MM, hy, hz + HANDOFF_ABOVE_MM))  # stays there: the way home needs a pose teleop can't plan, and a failing plan stalls the right arm too

    right.hold_until(left_open).move((tx + END_MM, ty, hz)).move((tx + END_MM, ty, GRASP_Z_MM + 2)).set_grip(0.0)
    right.move((tx + END_MM, ty, GRASP_Z_MM + ABOVE_MM))
    return left, right


def scored(bar_mm: Point, holding: bool, handed: bool = True) -> bool:
    """Success: the right gripper took the bar at some point (`handed`: no left-arm-only placement), and it
    now rests on the table within TOLERANCE_MM of the target with the right gripper let go."""
    on_table = abs(bar_mm[2] - (BAR_W_MM / 2 + TABLE_TOP_MM)) <= 5.0
    return handed and not holding and on_table and math.dist(bar_mm[:2], TARGET_MM) <= TOLERANCE_MM


async def place_bar(world, seed: int) -> None:
    """Reset the sim (the arms go home) and put the bar at the seed's start."""
    await world.do_command({"command": "reset"})
    bx, by = bar_start(seed)
    await world.do_command({"command": "set_prop_pose", "prop": BAR,
                            "position": [bx / 1000, by / 1000, (BAR_W_MM / 2 + TABLE_TOP_MM) / 1000], "orientation_wxyz": [1, 0, 0, 0]})


async def bar_mm(world) -> Point:
    pose = (await world.do_command({"command": "get_prop_pose", "prop": BAR}))["pose"]
    x, y, z = (v * 1000 for v in pose["position"])
    return x, y, z


async def score(world, right_gripper) -> bool:
    holding = (await right_gripper.is_holding_something()).is_holding_something
    return scored(await bar_mm(world), holding)
