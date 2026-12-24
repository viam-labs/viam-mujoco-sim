"""Shared by the language-blocks scripts: the tasks, the block layouts, the expert's planned motion with its
timed labels, and the scoring.

World frame, mm. A UR5e with a 2F-85 puts 50 mm coloured blocks in one bin, in the order a sentence gives.
A tool yaw is the heading of the tool's x axis, the one the jaws close along, from world +x, counterclockwise
seen from above; pointing down, that is the Viam pose o_z=-1, theta=180-yaw. Grips are the sim gripper's own
position scale: 100 open, 0 closed."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

COLOURS = ("red", "green", "blue")
PROPS = {c: f"{c}-block" for c in COLOURS}  # each block's prop name in language-blocks.json
Order = tuple[str, ...]
ORDERS: list[Order] = [o for n in (1, 2, 3) for o in itertools.permutations(COLOURS, n)]
# never demonstrated, so eval can ask whether a policy composes orders it has not seen
HELD_OUT: set[Order] = {("blue", "red"), ("green", "blue"), ("green", "red", "blue"), ("blue", "green", "red")}
TRAIN_ORDERS = [o for o in ORDERS if o not in HELD_OUT]
TRAIN_SEEDS = "0-599"
PROBE_SEEDS = "5000-5021"
BASELINE_SEEDS = "6000-6019"
EVAL_SEEDS = "10000-10049"

TABLE_TOP_MM = 5.0
BLOCK_MM = 50.0
BIN_MM = (500.0, 300.0)  # the bin's centre
BIN_HALF_MM = 112.5  # the bin mesh's 150 mm footprint scaled 1.5x, halved
BIN_RIM_MM = TABLE_TOP_MM + 80.0
AREA_X_MM, AREA_Y_MM = (380.0, 620.0), (-220.0, 80.0)  # where blocks start
MIN_GAP_MM = 105.0  # between block centres; at 90 the closing 2F-85 shoves a neighbour turned across its path
MAX_YAW_DEG = 45.0  # a cube repeats every quarter turn

OPEN, CLOSED = 100.0, 0.0
HOME_YAW_DEG = 0.0  # the UR5e's home points the tool down with this yaw
GRASP_Z_MM = TABLE_TOP_MM + 30.0  # tool point height that puts the pads on the block's sides
APPROACH_MM = (170.0, 230.0)  # tool point height for moving sideways: a held block clears the blocks and the rim
RELEASE_Z_MM = BIN_RIM_MM + 40.0  # the block's underside just over the rim
# where in the bin each block of a task goes, so none lands on another
SLOTS_MM = ((-55.0, -55.0), (55.0, -55.0), (0.0, 55.0))
SWERVE_MM = 40.0  # how far a carry's midpoint strays from the straight line
# at this speed a sampled track peaks at 57 of the arm's 60 deg/s (seed 86, joint index 5, passing the base):
# little room to raise it
SPEED_MM_S = 150.0
DOWN_MM_S = 100.0  # the last stretch to a grasp or a release
YAW_DEG_S = 45.0
SETTLE_S = 1.0  # before the jaws move: teleop converges on a pose behind the stream
JAWS_S = 1.0

MOTIONS = ("move above the block", "move down", "close the gripper", "move up", "move over the bin",
           "open the gripper")

Point = tuple[float, float, float]


def seeds(spec: str) -> range:
    """'0-599' -> range(0, 600); '7' -> range(7, 8)."""
    first, _, last = spec.partition("-")
    return range(int(first), int(last or first) + 1)


def order_for(seed: int, orders: list[Order]) -> Order:
    return orders[seed % len(orders)]


def task_text(order: Order) -> str:
    first, *rest = order
    return f"put the {first} block in the bin" + "".join(f", then the {c} block" for c in rest)


def layout(seed: int) -> dict[str, tuple[float, float, float]]:
    """Each colour's starting x mm, y mm and yaw degrees."""
    rng = random.Random(seed)
    points: list[tuple[float, float]] = []
    while len(points) < len(COLOURS):
        p = rng.uniform(*AREA_X_MM), rng.uniform(*AREA_Y_MM)
        if all(math.dist(p, q) >= MIN_GAP_MM for q in points):
            points.append(p)
    return {c: (x, y, rng.uniform(-MAX_YAW_DEG, MAX_YAW_DEG)) for c, (x, y) in zip(COLOURS, points)}


@dataclass(frozen=True)
class Span:
    """A labelled stretch of an episode: kind "subtask" or "motion"."""

    kind: str
    text: str
    start_s: float
    end_s: float


@dataclass
class Track:
    """The expert's script: (time s, tool point, tool yaw degrees, grip) knots, point and yaw linear between
    knots, the grip a step at its knot. Times are whole 10 Hz ticks."""

    knots: list[tuple[float, Point, float, float]]

    @property
    def t(self) -> float:
        return self.knots[-1][0]

    def _then(self, seconds: float, p: Point, yaw: float, grip: float) -> None:
        ticks = math.ceil(seconds * 10 - 1e-9)
        self.knots.append((round(self.t + ticks / 10, 1), p, yaw, grip))

    def move(self, p: Point, yaw: float, speed: float = SPEED_MM_S) -> None:
        _, at, was, grip = self.knots[-1]
        self._then(max(math.dist(at, p) / speed, abs(yaw - was) / YAW_DEG_S), p, yaw, grip)

    def hold(self, seconds: float) -> None:
        _, at, yaw, grip = self.knots[-1]
        self._then(seconds, at, yaw, grip)

    def set_grip(self, grip: float) -> None:
        t, at, yaw, _ = self.knots[-1]
        self.knots.append((t, at, yaw, grip))
        self.hold(JAWS_S)

    def sample(self, t: float) -> tuple[Point, float, float]:
        """(tool point, tool yaw, grip) at time t."""
        prev = self.knots[0]
        for knot in self.knots:
            if knot[0] <= t:
                prev = knot
                continue
            f = (t - prev[0]) / (knot[0] - prev[0])
            point = tuple(a + f * (b - a) for a, b in zip(prev[1], knot[1]))
            return point, prev[2] + f * (knot[2] - prev[2]), prev[3]
        return prev[1], prev[2], prev[3]


def plan(order: Order, seed: int, home: Point) -> tuple[Track, list[Span]]:
    """One episode's motion from the tool point at the start (home, pointing down at HOME_YAW_DEG) over the
    seed's layout, and its subtask and motion spans, each kind covering the whole track."""
    blocks = layout(seed)
    rng = random.Random(f"plan {seed}")  # a str seed, so the draws are independent of layout's
    track = Track([(0.0, home, HOME_YAW_DEG, OPEN)])
    spans: list[Span] = []

    def label(kind: str, text: str, start: float) -> None:
        spans.append(Span(kind, text, start, track.t))

    subtask = 0.0
    for colour, (sx, sy) in zip(order, SLOTS_MM):
        x, y, yaw = blocks[colour]
        above = (x, y, rng.uniform(*APPROACH_MM))

        start = track.t
        track.move(above, yaw)
        label("motion", "move above the block", start)
        start = track.t
        track.move((x, y, GRASP_Z_MM), yaw, DOWN_MM_S)
        track.hold(SETTLE_S)
        label("motion", "move down", start)
        start = track.t
        track.set_grip(CLOSED)
        label("motion", "close the gripper", start)
        start = track.t
        track.move(above, yaw, DOWN_MM_S)
        label("motion", "move up", start)
        label("subtask", f"pick up the {colour} block", subtask)
        subtask = track.t

        bx, by = BIN_MM[0] + sx, BIN_MM[1] + sy
        over = (bx, by, rng.uniform(*APPROACH_MM))
        middle = ((x + bx) / 2 + rng.uniform(-SWERVE_MM, SWERVE_MM),
                  (y + by) / 2 + rng.uniform(-SWERVE_MM, SWERVE_MM),
                  max(above[2], over[2]) + rng.uniform(0.0, SWERVE_MM))
        start = track.t
        track.move(middle, yaw / 2)
        track.move(over, 0.0)
        label("motion", "move over the bin", start)
        start = track.t
        track.move((bx, by, RELEASE_Z_MM), 0.0, DOWN_MM_S)
        track.hold(SETTLE_S)
        label("motion", "move down", start)
        start = track.t
        track.set_grip(OPEN)
        label("motion", "open the gripper", start)
        start = track.t
        track.move(over, 0.0, DOWN_MM_S)
        label("motion", "move up", start)
        label("subtask", f"put the {colour} block in the bin", subtask)
        subtask = track.t
    return track, spans


def binned(positions: Mapping[str, Sequence[float]]) -> set[str]:
    """The colours inside the bin. positions: colour -> the block centre's [x, y, z] in metres, as the world's
    get_prop_pose DoCommand returns it in pose["position"] (ask for the prop PROPS[colour])."""
    inside = set()
    for colour, position in positions.items():
        x, y, z = (v * 1000 for v in position)
        # z: a block on another in the bin counts, one held or perched over the rim doesn't
        if max(abs(x - BIN_MM[0]), abs(y - BIN_MM[1])) < BIN_HALF_MM and z < BIN_RIM_MM + 10:
            inside.add(colour)
    return inside


class OrderScore:
    """Scores one episode from what is in the bin, sampled through it."""

    def __init__(self, order: Order) -> None:
        self.order = order
        self.correct = 0  # blocks placed in order before the first mistake
        self._failed = False
        self._seen: set[str] = set()
        self._binned: set[str] = set()

    def update(self, binned: set[str]) -> None:
        new = binned - self._seen
        self._seen |= binned
        self._binned = set(binned)
        if not new or self._failed:
            return
        # two at once have no order to credit, so they are a mistake too; so is a block that goes in while an
        # earlier one is out, which would end up under the order's reverse once that one is put back
        if new == set(self.order[self.correct:self.correct + 1]) and set(self.order[:self.correct]) <= binned:
            self.correct += 1
        else:
            self._failed = True

    @property
    def success(self) -> bool:
        return not self._failed and self.correct == len(self.order) and self._binned == set(self.order)
