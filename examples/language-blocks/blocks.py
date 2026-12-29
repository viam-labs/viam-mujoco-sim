"""Shared by the language-blocks scripts: the tasks, the block layouts, the expert's planned motion with its
timed labels, the scoring, and the little the live scripts have in common.

World frame, mm. A UR5e with a 2F-85 puts 50 mm coloured blocks in one bin, in the order a sentence gives.
A tool yaw is the heading of the tool's x axis, the one the jaws close along, from world +x, counterclockwise
seen from above; pointing down, that is the Viam pose o_z=-1, theta=180-yaw. Grips are the sim gripper's own
position scale: 100 open, 0 closed."""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import math
import os
import random
import signal
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from viam.robot.client import RobotClient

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

# Demos only (plan's varied). Straight lines from one home, high until over a block, let a policy read the
# target off the arm's position: pi0.5 trained on them scored 0/10, and did not correct when parked beside one.
VARIED_START_P = 0.75  # so the arm is not always coming from home
START_X_MM, START_Y_MM = (340.0, 660.0), (-260.0, 100.0)  # where it can come from: around the blocks
START_Z_MM = (100.0, 330.0)  # low starts too: low and not over a block must happen
LOW_MM = 100.0  # no lower until the descent: the blocks' tops are at 55 and the bin's rim at 85
START_HOLD_S = 0.5  # held at a varied start before capture, so the arm is there and at rest
VARIED_APPROACH_MM = (100.0, 230.0)  # where the descent starts, so the last move sideways is often low
BUMP_P = 0.5  # of approaches pushed off course, to show the arm recovering
BUMP_AT = (0.3, 0.9)  # how far along the approach: from early to nearly there
BUMP_SIDE_MM = (40.0, 100.0)  # sideways: about the offsets a policy drifts by
BUMP_Z_MM = (LOW_MM, 230.0)  # and up or down, often into the low band
BUMP_SPEED_MM_S = 300.0  # twice the normal speed, so it reads as a push

# a block's centre above this (mm) has been picked up
LIFTED_MM = TABLE_TOP_MM + BLOCK_MM + 5.0
PLACE_Z_MM = TABLE_TOP_MM + BLOCK_MM / 2  # a block's centre when it stands on the table
RESET_S = 0.5  # for the reset world to be read back
SETTLE_SCENE_S = 1.0  # for the placed blocks to come to rest

RPC_S = 10.0  # a hung call fails the seed instead of the whole run
FAILURES_IN_A_ROW = 3  # seeds: more means the machine or a service is broken, not the seeds

MOTIONS = ("move above the block", "move down", "close the gripper", "move up", "move over the bin",
           "open the gripper")

Point = tuple[float, float, float]


def seeds(spec: str) -> range:
    """'0-599' -> range(0, 600); '7' -> range(7, 8)."""
    first, _, last = spec.partition("-")
    return range(int(first), int(last or first) + 1)


def order_for(seed: int, orders: list[Order]) -> Order:
    return orders[seed % len(orders)]


def orders_for(condition: str, n_blocks: int | None = None) -> list[Order]:
    """The orders an eval condition (seen, wording, held_out, steer or steps) draws from, of one length if given.
    Always in ORDERS' order, which order_for needs to agree between runs."""
    if condition == "steer":  # one block: another is named first
        n_blocks = 1 if n_blocks is None else n_blocks
        if n_blocks != 1:
            raise ValueError("steer is one block at a time")
    pool = [o for o in ORDERS if o in HELD_OUT] if condition == "held_out" else TRAIN_ORDERS
    orders = [o for o in pool if n_blocks in (None, len(o))]
    if not orders:
        raise ValueError(f"no {condition} order has {n_blocks} block(s)")
    return orders


def task_text(order: Order) -> str:
    first, *rest = order
    return f"put the {first} block in the bin" + "".join(f", then the {c} block" for c in rest)


def pick_text(colour: str) -> str:
    """The subtask for going to get a block."""
    return f"pick up the {colour} block"


def empty_subtask(message: str) -> bool:
    """Whether vla's policy or controller is saying the policy wrote nothing when asked for a subtask."""
    return "generated an empty subtask" in message or "returned an empty" in message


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
    # (start s, end s) of each push off course, so those frames can be left out; not in the repr, which the
    # test of the unvaried plan hashes
    bumps: list[tuple[float, float]] = field(default_factory=list, repr=False)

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


def sideways(x: float, y: float, heading: float, distance: float) -> tuple[float, float]:
    """Where a bump from x, y ends. From inside the start region it stays inside, shortened, or turned back if
    that leaves less than the least bump. From outside (on the way from home or the bin) it goes as drawn."""
    (x0, x1), (y0, y1) = START_X_MM, START_Y_MM
    dx, dy = math.cos(heading), math.sin(heading)
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return x + distance * dx, y + distance * dy
    mx, my = (x0 + x1) / 2 - x, (y0 + y1) / 2 - y
    away = math.hypot(mx, my)
    # the last is for a corner, where neither way along a diagonal has room; it is never needed elsewhere
    for ux, uy in ((dx, dy), (-dx, -dy), (mx / (away or 1.0), my / (away or 1.0))):
        room = min(((hi if u > 0 else lo) - at) / u
                   for at, u, lo, hi in ((x, ux, x0, x1), (y, uy, y0, y1)) if u)
        if room >= BUMP_SIDE_MM[0]:
            break
    length = min(distance, room)
    return x + length * ux, y + length * uy


def _bump(track: Track, rng: random.Random, above: Point, yaw: float) -> None:
    """Part of the way to above, a shove sideways and up or down; the caller then goes on to above."""
    _, at, was, _ = track.knots[-1]
    f = rng.uniform(*BUMP_AT)
    x, y, z = (a + f * (b - a) for a, b in zip(at, above))
    turned = was + f * (yaw - was)
    track.move((x, y, z), turned)
    x, y = sideways(x, y, rng.uniform(0.0, math.tau), rng.uniform(*BUMP_SIDE_MM))
    start = track.t
    track.move((x, y, rng.uniform(*BUMP_Z_MM)), turned, BUMP_SPEED_MM_S)
    track.bumps.append((start, track.t))


def plan(order: Order, seed: int, home: Point, varied: bool = False) -> tuple[Track, list[Span]]:
    """One episode's motion over the seed's layout, and its subtask and motion spans, each kind covering the
    whole track. It starts at home, pointing down at HOME_YAW_DEG; varied (for demos) can start elsewhere,
    come in low and be bumped off course, so the arm must be driven to the first knot beforehand."""
    blocks = layout(seed)
    # a str seed, so the draws are independent of layout's
    rng = random.Random(f"{'varied' if varied else 'plan'} {seed}")
    start_at, start_yaw = home, HOME_YAW_DEG
    if varied and rng.random() < VARIED_START_P:
        start_at = (rng.uniform(*START_X_MM), rng.uniform(*START_Y_MM), rng.uniform(*START_Z_MM))
        start_yaw = rng.uniform(-MAX_YAW_DEG, MAX_YAW_DEG)
    track = Track([(0.0, start_at, start_yaw, OPEN)])
    spans: list[Span] = []

    def label(kind: str, text: str, start: float) -> None:
        spans.append(Span(kind, text, start, track.t))

    subtask = 0.0
    for colour, (sx, sy) in zip(order, SLOTS_MM):
        x, y, yaw = blocks[colour]
        above = (x, y, rng.uniform(*(VARIED_APPROACH_MM if varied else APPROACH_MM)))

        start = track.t
        if varied and rng.random() < BUMP_P:
            _bump(track, rng, above, yaw)
        track.move(above, yaw)
        label("motion", "move above the block", start)
        start = track.t
        track.move((x, y, GRASP_Z_MM), yaw, DOWN_MM_S)
        track.hold(SETTLE_S)
        label("motion", "move down", start)
        start = track.t
        track.set_grip(CLOSED)
        label("motion", "close the gripper", start)
        # a held block must clear the blocks and the rim, however low the approach was
        lifted = (x, y, rng.uniform(*APPROACH_MM)) if varied else above
        start = track.t
        track.move(lifted, yaw, DOWN_MM_S)
        label("motion", "move up", start)
        label("subtask", pick_text(colour), subtask)
        subtask = track.t

        bx, by = BIN_MM[0] + sx, BIN_MM[1] + sy
        over = (bx, by, rng.uniform(*APPROACH_MM))
        middle = ((x + bx) / 2 + rng.uniform(-SWERVE_MM, SWERVE_MM),
                  (y + by) / 2 + rng.uniform(-SWERVE_MM, SWERVE_MM),
                  max(lifted[2], over[2]) + rng.uniform(0.0, SWERVE_MM))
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
    def failed(self) -> bool:
        """A mistake was made: nothing later can make the run succeed."""
        return self._failed

    @property
    def success(self) -> bool:
        return not self._failed and self.correct == len(self.order) and self._binned == set(self.order)


class Referee:
    """An OrderScore fed only while the gripper holds nothing, so a block dipped in the bin doesn't count."""

    def __init__(self, order: Order) -> None:
        self.score = OrderScore(order)
        self.picked: str | None = None  # the first block lifted
        self.lifts: list[str] = []  # every block lifted, in turn
        self._was_holding = False
        self._lifting = False  # this grasp's block is in lifts
        self._resting_up: set[str] = set()  # as high as a lifted block with nothing held: on another in the bin

    def see(self, positions: Mapping[str, Sequence[float]], holding: bool, tool: Point | None = None) -> None:
        """positions in metres; tool (mm) tells two raised blocks apart."""
        up = [c for c, p in positions.items() if p[2] * 1000 > LIFTED_MM]
        if holding:
            if self.picked is None:
                self.picked = _lifted_one(up, positions, tool)
            if not self._lifting:
                colour = _lifted_one([c for c in up if c not in self._resting_up], positions, tool)
                if colour:
                    self.lifts.append(colour)
                    self._lifting = True
        # two readings in a row: a grasp's contacts can drop out for one while the block is carried
        elif not self._was_holding:
            self.score.update(binned(positions))
            self._lifting, self._resting_up = False, set(up)
        self._was_holding = holding


def _lifted_one(up: list[str], positions: Mapping[str, Sequence[float]], tool: Point | None) -> str | None:
    """Which of the raised blocks the gripper has; None if that can't be told."""
    if len(up) > 1 and tool is not None:
        up = [min(up, key=lambda c: math.dist([v * 1000 for v in positions[c]], tool))]
    return up[0] if len(up) == 1 else None


# -- the live scripts ------------------------------------------------------------------


class Clock:
    """The scripts' time, so tests can run them without waiting."""

    monotonic = staticmethod(time.monotonic)
    time = staticmethod(time.time)
    sleep = staticmethod(asyncio.sleep)


async def bounded(call):
    return await asyncio.wait_for(call, RPC_S)


async def finish(call):
    """A cleanup call, run to the end even if the script is cancelled while it is in flight. The cancel is what
    comes out then, whether or not the call worked."""
    task = asyncio.ensure_future(call)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait([task])
        if not task.cancelled():
            task.exception()  # seen, so asyncio doesn't report it as lost
        raise


def stop_if_cancelled() -> None:
    """A cleanup call that fails raises its own error in place of the cancel (a signal or Ctrl-C) it was
    cleaning up for, so ask the task before starting anything more."""
    if asyncio.current_task().cancelling():
        raise asyncio.CancelledError from None  # the RPC error can name the machine


def cancel_on_signals() -> list[str]:
    """SIGTERM and SIGHUP cancel the current task, so the script's cleanup runs as on Ctrl-C. Only the first:
    another must not cut the cleanup short. One already ignored, as nohup does SIGHUP, stays ignored. The
    returned list gets the signal's name."""
    task, loop, got = asyncio.current_task(), asyncio.get_running_loop(), []

    def stop(name: str) -> None:
        if not got:
            got.append(name)
            task.cancel()

    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) != signal.SIG_IGN:
            loop.add_signal_handler(sig, stop, sig.name)
    return got


def opening(meta: Mapping | None) -> float | None:
    """The jaw's opening, 0 closed to 100 open, from the meta of the sim gripper's IsHoldingSomething reply;
    None if it doesn't say."""
    if not meta or not {"jaw", "open", "closed"} <= meta.keys() or meta["closed"] == meta["open"]:
        return None
    return 100.0 * (meta["closed"] - meta["jaw"]) / (meta["closed"] - meta["open"])


async def look(world, gripper, meta: dict | None = None) -> tuple[dict[str, list[float]], bool]:
    """(each block's position in metres, whether the gripper holds something), for Referee.see. meta, if
    given, gets the rest of the gripper's reply, for opening."""
    replies = await asyncio.gather(
        *(world.do_command({"command": "get_prop_pose", "prop": PROPS[c]}) for c in COLOURS))
    # read after the positions, so a block released between the two reads was released where it was seen
    status = await gripper.is_holding_something()
    if meta is not None:
        meta.update(status.meta or {})
    return {c: list(r["pose"]["position"]) for c, r in zip(COLOURS, replies)}, status.is_holding_something


async def reset_scene(world, gripper, motion, seed: int, clock: Clock):
    """Reset, open the gripper and lay the seed's blocks out; returns the gripper's home pose. The motion
    service must not be teleoperating."""
    await world.do_command({"command": "reset"})
    await gripper.open()
    await clock.sleep(RESET_S)
    for colour, (x, y, yaw) in layout(seed).items():
        half = math.radians(yaw) / 2
        await world.do_command({"command": "set_prop_pose", "prop": PROPS[colour],
                                "position": [x / 1000, y / 1000, PLACE_Z_MM / 1000],
                                "orientation_wxyz": [math.cos(half), 0.0, 0.0, math.sin(half)]})
    await clock.sleep(SETTLE_SCENE_S)
    return (await motion.get_pose("pick-gripper", "world")).pose


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_row(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def latest_successes(rows: list[dict]) -> dict[int, dict]:
    """seed -> its latest successful episode: the one that is trained on."""
    return {r["seed"]: r for r in rows if r["success"]}


def add_connection_args(parser: argparse.ArgumentParser) -> None:
    for name, variable in (("address", "VIAM_ADDRESS"), ("key_id", "VIAM_API_KEY_ID"), ("key", "VIAM_API_KEY")):
        parser.add_argument(name, nargs="?", default=os.environ.get(variable), help=f"or ${variable}")


def check_connection_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not (args.address and args.key_id and args.key):
        parser.error("give <address> <key-id> <key>, or set VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY")


def scrub(error: object, args) -> str:
    """An error's text without the machine's address or keys, which RPC errors can carry."""
    text = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    for secret in (args.key, args.key_id, args.address):
        if secret:
            text = text.replace(secret, "<redacted>")
    return text


async def connect(args: argparse.Namespace) -> RobotClient:
    try:  # both calls can fail with the address or key id in the message
        options = RobotClient.Options.with_api_key(api_key=args.key, api_key_id=args.key_id)
        options.log_level = logging.ERROR  # the SDK logs the address at lower levels
        return await RobotClient.at_address(args.address, options)
    except Exception as e:  # a traceback would print the address
        sys.exit(f"could not connect: {scrub(e, args)}")
