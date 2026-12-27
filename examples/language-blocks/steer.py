"""The steerable scene (steerable-blocks.json), beside blocks.py's: two blocks each of red, green and blue,
the grey bin and a yellow one. Also the commands a planner can give there (commands.json) and the scripted
expert's demos of them. World frame and units as in blocks.py.

The policy sees one moment, so the same scene and command must never call for two different things: a
command ends in something visible and then holds still, or keeps going until the next one."""

from __future__ import annotations

import itertools
import json
import math
import random
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b

HERE = Path(__file__).parent
# The yellow bin mirrors the grey one across the blocks. Beside it on the base side, at (270, 300), the carries
# passing the base would peak at 67 of the arm's 60 deg/s; here they peak at 52.
BINS = {"grey": b.BIN_MM, "yellow": (500.0, -420.0)}
# the two of a colour; a short layout takes one of each colour first
NAMES = tuple(f"{c}-block{second}" for c in b.COLOURS for second in ("", "-2"))
# where the expert moves the tool while it isn't over a bin
WORK_X_MM, WORK_Y_MM, WORK_Z_MM = (340, 660), (-260, 100), (100, 330)
# x, y, z mm: on the floor behind the scene camera, for the blocks an episode doesn't use
PARKED = {name: (2000.0 + 150.0 * i, 0.0, b.BLOCK_MM / 2) for i, name in enumerate(NAMES)}
TRIES = 200  # rejected draws before a layout starts over: the first few blocks can leave no room for the rest
PICTURE = 256  # points are given from 0 to 255 both ways, whatever the camera's resolution

_ITEMS = {c["name"]: c for c in json.loads((HERE / "steerable-blocks.json").read_text())["components"]}
_TABLE = _ITEMS["table"]["frame"]
_CAMERA = _ITEMS["scene-cam"]


def colour_of(name: str) -> str:
    return name.split("-")[0]


def layout(seed: int, n: int = 6) -> dict[str, tuple[float, float, float]]:
    """n blocks' starting x mm, y mm and yaw degrees, by prop name."""
    if n > len(NAMES):
        raise ValueError(f"the scene has {len(NAMES)} blocks, not {n}")
    rng = random.Random(f"steer {seed}")
    points: list[tuple[float, float]] = []
    rejected = 0
    while len(points) < n:
        p = rng.uniform(*b.AREA_X_MM), rng.uniform(*b.AREA_Y_MM)
        if all(math.dist(p, q) >= b.MIN_GAP_MM for q in points):
            points.append(p)
            continue
        rejected += 1
        if rejected == TRIES:
            points, rejected = [], 0
    names = sorted(NAMES, key=lambda name: name.endswith("-2"))[:n]
    return {name: (x, y, rng.uniform(-b.MAX_YAW_DEG, b.MAX_YAW_DEG)) for name, (x, y) in zip(names, points)}


def where(position: Sequence[float]) -> str:
    """"grey" or "yellow" (in that bin), "table" (on or above it) or "lost" (off it). position: a block centre's
    [x, y, z] in metres, as get_prop_pose returns it."""
    x, y, z = (v * 1000 for v in position)
    for name, (bx, by) in BINS.items():
        if max(abs(x - bx), abs(y - by)) < b.BIN_HALF_MM and z < b.BIN_RIM_MM + 10:  # as b.binned
            return name
    over = all(abs(v - _TABLE["translation"][k]) <= _TABLE["geometry"][k] / 2 for k, v in (("x", x), ("y", y)))
    # the floor is only just under the table top, so off the table is told by x and y
    return "table" if over and z > b.TABLE_TOP_MM else "lost"


def pixel(point_mm: Sequence[float]) -> tuple[int, int] | None:
    """Where a world point shows in the scene camera's picture, x right and y down from the top left, both
    scaled to 0 to 255; None if it is outside the picture."""
    attrs = _CAMERA["attributes"]
    at = [_CAMERA["frame"]["translation"][k] for k in "xyz"]
    forward = _unit([t * 1000 - a for t, a in zip(attrs["target"], at)])
    right = _unit([forward[1], -forward[0], 0.0])  # level, as the sim aims a camera with a target
    down = [forward[1] * right[2] - forward[2] * right[1], forward[2] * right[0] - forward[0] * right[2],
            forward[0] * right[1] - forward[1] * right[0]]
    ray = [p - a for p, a in zip(point_mm, at)]
    depth = math.sumprod(ray, forward)
    if depth <= 0:
        return None
    width, height = attrs["width"], attrs["height"]
    focal = height / 2 / math.tan(math.radians(attrs["fov_deg"]) / 2)
    u = width / 2 + focal * math.sumprod(ray, right) / depth
    v = height / 2 + focal * math.sumprod(ray, down) / depth
    if not (0 <= u < width and 0 <= v < height):
        return None
    return int(u * PICTURE / width), int(v * PICTURE / height)


def _unit(v: list[float]) -> list[float]:
    length = math.hypot(*v)
    return [c / length for c in v]


# -- commands ---------------------------------------------------------------------------

# commands.json is the list a planner gets; <colour>, <bin> and [x, y] are its placeholders
KINDS = {c["text"]: c["kind"] for c in json.loads((HERE / "commands.json").read_text())["commands"]}
# verb of a direction -> (axis, sign)
DIRECTIONS = {"move left": (1, 1), "move right": (1, -1), "move forward": (0, 1), "move back": (0, -1),
              "move up": (2, 1), "move down": (2, -1)}
WORK_MM = (WORK_X_MM, WORK_Y_MM, WORK_Z_MM)
GOAL_HOLD_S = 2.0  # after a goal command, inside its span: what the policy sees of a command's end
STILL_EXTRA_S = 2.0  # "hold still" lasts up to this much longer, for frames enough
KEEP_GOING_S = (3.0, 6.0)
KEEP_GOING_MM_S = 60.0
POINTED_P = 1 / 3
CLOSE_BY_MM = 60.0  # of a block, sideways: the arm is as good as over it
FARTHER_P = 0.8  # of pointed commands with two of the colour to choose: without a point the nearest is meant
# the 2F-85 from its tool point, and the bin's outer wall from its centre: what a start must keep clear
JAWS_ALONG_MM, JAWS_ACROSS_MM, JAWS_BELOW_MM = 76.0, 38.0, 18.0
BIN_OUTER_MM = 114.0
CLEAR_MM = 10.0
MIN_ROOM_MM = 40.0  # to the edge, for a direction to be given: the obedience test's least travel
# lower than this beside a bin, moving sideways could meet its rim: the rim, 10 mm, and a held block below
# the tool point, which is also more than the fingers reach
RIM_CLEAR_Z_MM = b.BIN_RIM_MM + 10 + b.GRASP_Z_MM - b.PLACE_Z_MM + b.BLOCK_MM / 2
# from a bin's centre, the reach in x and y within which a held block can meet the rim
BIN_ZONE_MM = b.BIN_HALF_MM + b.BLOCK_MM / 2 * math.sqrt(2)


@dataclass(frozen=True)
class State:
    """The scene between two commands. at: the tool point, mm. held: the prop in the jaws, whose entry in
    blocks is still where it was picked up. blocks: the blocks present, as (x mm, y mm, yaw degrees); one in
    a bin is at its slot."""

    at: tuple[float, float, float]
    yaw: float
    grip: float
    held: str | None
    blocks: dict[str, tuple[float, float, float]]


@dataclass(frozen=True)
class Command:
    text: str
    kind: str  # "goal" or "keep_going"
    verb: str  # "pick up", "put", "move above", "move over", "open", "close", a direction, or "hold still"
    target: str | None  # the prop (block verbs) or bin ("move over") it is about


@dataclass(frozen=True)
class Span(b.Span):
    """A command's stretch of a plan, with what done() needs to judge it."""

    command: Command
    before: State
    interrupted: bool = False


def _command(template: str, verb: str, target: str | None = None, colour: str = "", bin_name: str = "") -> Command:
    text = template.replace("<colour>", colour).replace("<bin>", bin_name)
    return Command(text, KINDS[template], verb, target)


def bin_of(position: Sequence[float]) -> str | None:
    """Which bin a point (mm) is over, by x and y."""
    return next((n for n, (x, y) in BINS.items()
                 if max(abs(position[0] - x), abs(position[1] - y)) < b.BIN_HALF_MM), None)


def _outside(state: State, colour: str) -> list[str]:
    """The blocks of a colour on the table: neither held nor in a bin."""
    return [n for n, p in state.blocks.items()
            if colour_of(n) == colour and n != state.held and not bin_of(p)]


def _colours_in(state: State, bin_name: str) -> set[str]:
    return {colour_of(n) for n, p in state.blocks.items() if n != state.held and bin_of(p) == bin_name}


def _slot(state: State, bin_name: str) -> tuple[float, float]:
    """The first place in the bin with no block; its centre if the bin is full."""
    x, y = BINS[bin_name]
    for dx, dy in b.SLOTS_MM:
        if all(math.dist((x + dx, y + dy), p[:2]) >= b.BLOCK_MM
               for n, p in state.blocks.items() if n != state.held):
            return x + dx, y + dy
    return x, y


def _nearest(names: Sequence[str], state: State) -> str:
    return min(names, key=lambda n: math.dist(state.at[:2], state.blocks[n][:2]))


def _over_block(state: State, name: str) -> bool:
    return math.dist(state.at[:2], state.blocks[name][:2]) < 20 and state.at[2] >= b.LOW_MM - 5


def _graspable(state: State) -> str | None:
    """The block that closing the jaws here would take."""
    if state.held or state.at[2] > b.GRASP_Z_MM + 5:
        return None
    return next((n for n, (x, y, yaw) in state.blocks.items()
                 if math.dist(state.at[:2], (x, y)) <= 5 and abs((yaw - state.yaw + 45) % 90 - 45) <= 5), None)


def _may_open(state: State) -> bool:
    if state.held is None or state.at[2] <= b.GRASP_Z_MM + 5:
        return True
    name = bin_of(state.at)
    return (name is not None and colour_of(state.held) not in _colours_in(state, name)
            and math.dist(state.at[:2], _slot(state, name)) < 15)


def _near_bin(at: Sequence[float]) -> bool:
    return any(max(abs(at[0] - x), abs(at[1] - y)) < BIN_ZONE_MM for x, y in BINS.values())


def _room(state: State, verb: str) -> float:
    """How far a direction can go before the work area's edge; 0 where it isn't safe to go that way."""
    axis, sign = DIRECTIONS[verb]
    z = state.at[2]
    if axis < 2:
        # sideways only above the blocks and rims, and from no farther out than the work area's sides
        low, high = WORK_MM[1 - axis]
        if not (low - 1e-6 <= state.at[1 - axis] <= high + 1e-6) or z < b.LOW_MM - 1e-6 or (
                _near_bin(state.at) and z < RIM_CLEAR_Z_MM - 1e-6):
            return 0.0
    elif sign < 0 and state.held is not None and _near_bin(state.at):
        return 0.0  # it would set the block on a rim, or leave it too low to move away
    return max(sign * (WORK_MM[axis][sign > 0] - state.at[axis]), 0.0)


def allowed(state: State) -> list[Command]:
    """The commands that are safe in this state and not already done. One about a block is listed once for
    each block it could mean: the two of a colour have the same text."""
    commands = []
    held = colour_of(state.held) if state.held else None
    empty_closed = state.held is None and state.grip == b.CLOSED
    for colour in b.COLOURS:
        outside = _outside(state, colour)
        over = any(_over_block(state, n) for n in outside)
        for name in outside:
            if colour != held and not over:
                commands.append(_command("move above the <colour> block", "move above", name, colour))
            if state.held is None and not empty_closed:
                commands.append(_command("pick up the <colour> block", "pick up", name, colour))
        if state.held is None and not empty_closed:
            commands += [_command("put the <colour> block in the <bin> bin", "put", name, colour, bin_name)
                         for name in outside for bin_name in BINS if colour not in _colours_in(state, bin_name)]
    for bin_name in BINS:
        if held not in _colours_in(state, bin_name):
            if held:
                commands.append(_command("put the <colour> block in the <bin> bin", "put", state.held, held,
                                         bin_name))
            if not (bin_of(state.at) == bin_name and state.at[2] >= b.BIN_RIM_MM):
                commands.append(_command("move over the <bin> bin", "move over", bin_name, bin_name=bin_name))
    if state.grip == b.CLOSED:
        if _may_open(state):
            commands.append(_command("open the gripper", "open"))
    # low down, closing on anything but a block squarely between the jaws would shove it
    elif (state.at[2] >= b.LOW_MM - 1e-6 or _graspable(state)
          or all(math.dist(state.at[:2], p[:2]) >= b.MIN_GAP_MM for p in state.blocks.values())):
        commands.append(_command("close the gripper", "close"))
    commands += [_command(verb, verb) for verb in DIRECTIONS if _room(state, verb) >= MIN_ROOM_MM]
    commands.append(_command("hold still", "hold still"))
    return commands


def _colour_in(text: str) -> str | None:
    return next((c for c in b.COLOURS if f"{c} block" in text), None)


def _bin_in(text: str) -> str | None:
    return next((n for n in BINS if f"{n} bin" in text), None)


def _resolve(command: Command, state: State) -> Command:
    """The command with the block a plain one means: the held one, else the nearest to the gripper."""
    if command.verb not in ("pick up", "put", "move above") or " at [" in command.text:
        return command
    if command.verb == "put" and state.held:
        return replace(command, target=state.held)
    return replace(command, target=_nearest(_outside(state, _colour_in(command.text)), state))


def pointed(command: Command, state: State) -> str:
    """The command's text with its object's place in the scene camera's picture; unchanged for one with no
    block or bin, or one outside the picture."""
    if command.verb == "move over":
        x, y = BINS[command.target]
        point, after = (x, y, (b.TABLE_TOP_MM + b.BIN_RIM_MM) / 2), "bin"
    elif command.verb in ("pick up", "put", "move above"):
        if command.target == state.held:
            x, y, z = state.at
            point = (x, y, z - b.GRASP_Z_MM + b.PLACE_Z_MM)
        else:
            point = (*state.blocks[command.target][:2], b.PLACE_Z_MM)
        after = "block"
    else:
        return command.text
    seen = pixel(point)
    if seen is None:
        return command.text
    return command.text.replace(f" {after}", f" {after} at [{seen[0]}, {seen[1]}]", 1)


# -- the expert's motion -------------------------------------------------------------------


class _Motion:
    """One command's motion added to a track, and what it does to the blocks, by time."""

    def __init__(self, track: b.Track, state: State, rng: random.Random) -> None:
        self.track, self.rng = track, rng
        self.changes = [(track.t, state.held, state.blocks)]

    @property
    def state(self) -> State:
        _, at, yaw, grip = self.track.knots[-1]
        _, held, blocks = self.changes[-1]
        return State(at, yaw, grip, held, blocks)

    def jaws(self, grip: float, held: str | None, blocks: dict) -> None:
        self.changes.append((self.track.t, held, blocks))
        self.track.set_grip(grip)

    def lift(self, clear_mm: float) -> None:
        """Straight up to travel height, if lower than clear_mm, or than a bin's rim asks beside it."""
        x, y, z = self.state.at
        if _near_bin(self.state.at):
            clear_mm = max(clear_mm, RIM_CLEAR_Z_MM)
        if z < clear_mm - 1e-6:
            self.track.move((x, y, self.rng.uniform(*b.APPROACH_MM)), self.state.yaw, b.DOWN_MM_S)

    def pick(self, name: str) -> None:
        x, y, yaw = self.state.blocks[name]
        away = math.dist(self.state.at[:2], (x, y))
        # already over it and lined up, as when a command is cut on the way down: straight on down, as every
        # other demo does from there
        if away > 1 or abs(self.state.yaw - yaw) > 5:
            if away > 1:
                self.lift(b.LOW_MM)  # off to the side and low
            height = self.rng.uniform(*b.VARIED_APPROACH_MM)
            if away < CLOSE_BY_MM:  # around it: no going back up
                height = min(height, max(self.state.at[2], b.LOW_MM))
            self.track.move((x, y, height), yaw)
        self.track.move((x, y, b.GRASP_Z_MM), yaw, b.DOWN_MM_S)
        self.track.hold(b.SETTLE_S)
        self.jaws(b.CLOSED, name, self.state.blocks)
        self.track.move((x, y, self.rng.uniform(*b.APPROACH_MM)), yaw, b.DOWN_MM_S)

    def carry(self, bin_name: str) -> None:
        """Over the bin's next slot, as blocks.plan carries."""
        state, rng = self.state, self.rng
        end = _slot(state, bin_name)
        self.lift(b.APPROACH_MM[0] if state.held else b.LOW_MM)
        x, y, z = self.state.at
        over = (*end, rng.uniform(*b.APPROACH_MM))
        high = min(max(z, over[2]) + rng.uniform(0.0, b.SWERVE_MM), b.APPROACH_MM[1] + b.SWERVE_MM)
        middle = ((x + end[0]) / 2 + rng.uniform(-b.SWERVE_MM, b.SWERVE_MM),
                  (y + end[1]) / 2 + rng.uniform(-b.SWERVE_MM, b.SWERVE_MM), high)
        self.track.move(middle, state.yaw / 2)
        self.track.move(over, 0.0)

    def release(self) -> None:
        state = self.state
        x, y, _ = state.at
        # within a few mm of a slot it is that slot: the block stands where the state says it does
        name = bin_of(state.at)
        if name and math.dist((x, y), _slot(state, name)) < 15:
            x, y = _slot(state, name)
        self.jaws(b.OPEN, None, {**state.blocks, state.held: (x, y, state.yaw)})

    def put(self, name: str, bin_name: str) -> None:
        if self.state.held is None:
            self.pick(name)
        end = _slot(self.state, bin_name)
        if math.dist(self.state.at[:2], end) > 5:
            self.carry(bin_name)
        self.lift(b.APPROACH_MM[0])
        over = self.state.at
        self.track.move((*end, b.RELEASE_Z_MM), 0.0, b.DOWN_MM_S)
        self.track.hold(b.SETTLE_S)
        self.release()
        self.track.move((*end, max(over[2], b.APPROACH_MM[0])), 0.0, b.DOWN_MM_S)

    def direction(self, verb: str) -> None:
        axis, sign = DIRECTIONS[verb]
        state = self.state
        seconds = self.rng.randint(*(round(s * 10) for s in KEEP_GOING_S)) / 10
        travel = min(_room(state, verb), KEEP_GOING_MM_S * seconds)
        end = self.track.t + seconds
        if travel > 0:
            at = list(state.at)
            at[axis] += sign * travel
            self.track.move(tuple(at), state.yaw, KEEP_GOING_MM_S)
        if end - self.track.t > 0.05:  # at the edge
            self.track.hold(end - self.track.t)

    def run(self, command: Command) -> None:
        verb, state = command.verb, self.state
        if verb == "pick up":
            self.pick(command.target)
        elif verb == "put":
            self.put(command.target, _bin_in(command.text))
        elif verb == "move above":
            x, y, yaw = state.blocks[command.target]
            self.lift(b.APPROACH_MM[0] if state.held else b.LOW_MM)
            self.track.move((x, y, self.rng.uniform(*b.APPROACH_MM)), self.state.yaw if state.held else yaw)
        elif verb == "move over":
            self.carry(command.target)
        elif verb == "open":
            if state.held:
                self.release()
            else:
                self.track.set_grip(b.OPEN)
        elif verb == "close":
            name = _graspable(state)
            if name:
                self.jaws(b.CLOSED, name, state.blocks)
            else:
                self.track.set_grip(b.CLOSED)
        elif verb in DIRECTIONS:
            self.direction(verb)
        else:
            self.track.hold(self.rng.uniform(0.0, STILL_EXTRA_S))


def perform(track: b.Track, spans: list, state: State, command: Command, rng: random.Random,
            cut_s: float | None = None, hold: bool = True) -> State:
    """Adds the command's motion to a track that stands at state, and its subtask span; returns the state at
    the end. cut_s seconds in, if that is before the end, the motion stops and the span is interrupted. hold:
    a goal command's end is held still; off for all but the last clause of a sort sentence."""
    command = _resolve(command, state)
    start = track.t
    motion = _Motion(track, state, rng)
    motion.run(command)
    if command.kind == "goal" and hold:
        track.hold(GOAL_HOLD_S)
    interrupted = False
    if cut_s is not None and (end := round(start + cut_s, 1)) < track.t:
        point, yaw, grip = track.sample(end)
        track.knots = [k for k in track.knots if k[0] <= end]
        if track.knots[-1][0] < end:
            track.knots.append((end, point, yaw, grip))
        interrupted = True
    spans.append(Span("subtask", command.text, start, track.t, command, state, interrupted))
    _, held, blocks = [c for c in motion.changes if c[0] < track.t or not interrupted][-1]
    _, at, yaw, grip = track.knots[-1]
    return State(at, yaw, grip, held, blocks)


def done(command: Command, before: State, positions: Mapping[str, Sequence[float]], holding: bool,
         opening: float, tool: Sequence[float]) -> bool:
    """Whether a command's end is true in the simulator. before: the state it was given in. positions: each
    block's [x, y, z] in metres by prop name, as get_prop_pose returns it. opening: the jaws', 0 to 100. tool:
    the tool point, mm."""
    verb = command.verb
    at = {n: [v * 1000 for v in p] for n, p in positions.items()}
    meant = []  # the blocks that would do: the one pointed at, else any of the colour that was out of the bins
    if verb in ("pick up", "put", "move above"):
        if " at [" in command.text:
            meant = [command.target]
        else:
            colour = _colour_in(command.text)
            meant = _outside(before, colour)
            if before.held and colour_of(before.held) == colour:
                meant.append(before.held)
    if verb == "pick up":
        return holding and any(at[n][2] > b.LIFTED_MM and math.dist(at[n], tool) < 60 for n in meant)
    if verb == "put":
        return (not holding and opening > 50 and tool[2] >= b.LOW_MM
                and any(where(positions[n]) == _bin_in(command.text) for n in meant))
    if verb == "move above":
        return tool[2] >= b.LOW_MM - 5 and any(math.dist(at[n][:2], tool[:2]) < 25 for n in meant)
    if verb == "move over":
        return tool[2] >= b.LOW_MM - 5 and bin_of(tool) == command.target
    if verb == "open":
        return not holding and opening > 90
    if verb == "close":
        return holding or opening < 10
    moved = [v - w for v, w in zip(tool, before.at)]
    if verb == "hold still":
        return math.hypot(*moved) < 20
    axis, sign = DIRECTIONS[verb]
    along = sign * moved[axis]
    across = math.hypot(*(v for i, v in enumerate(moved) if i != axis))
    return along >= min(MIN_ROOM_MM, _room(before, verb)) - 10 and across <= along + 10


# -- start states and episodes -----------------------------------------------------------

COMMAND_TASK = "follow the current command"  # stands in for the task of an episode that has none
SEEDS = {"sort": (range(20000, 20120), range(24000, 24005)), "branch": (range(21000, 21160), range(24010, 24016)),
         "switch": (range(22000, 22060), range(24020, 24025)), "recover": (range(23000, 23060), range(24030, 24034))}
MOVED_MOST = 3  # blocks an episode moves


@dataclass
class Plan:
    track: b.Track
    spans: list[Span]
    task: str | None  # a sort episode's full-task sentence
    start: State
    commands: list[str]


def kind_of(seed: int) -> str:
    for kind, ranges in SEEDS.items():
        if any(seed in r for r in ranges):
            return kind
    raise ValueError(f"seed {seed} is in no demo set")


def _scene(rng: random.Random, seed: int, fewest: int, binned_p: float) -> dict:
    """The seed's layout with some blocks left out, at random so that colour says nothing about how many,
    and some already in bins. At least one stays on the table."""
    blocks = layout(seed)
    present = rng.sample(NAMES, rng.randint(fewest, len(NAMES)))
    blocks = {n: blocks[n] for n in NAMES if n in present}
    out = len(blocks)
    for name in rng.sample(list(blocks), len(blocks)):
        bin_name = rng.choice(list(BINS))
        state = State((0.0, 0.0, 0.0), 0.0, b.OPEN, None, blocks)
        if out > 1 and rng.random() < binned_p and colour_of(name) not in _colours_in(state, bin_name):
            blocks[name] = (*_slot(state, bin_name), rng.uniform(-b.MAX_YAW_DEG, b.MAX_YAW_DEG))
            out -= 1
    return blocks


def _clear_of_bins(at: Sequence[float], yaw: float) -> bool:
    """Whether the jaws there, open or closed, are clear of both bins' walls."""
    if at[2] - JAWS_BELOW_MM >= b.BIN_RIM_MM + CLEAR_MM:
        return True
    cos, sin = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
    reach = (JAWS_ALONG_MM * cos + JAWS_ACROSS_MM * sin, JAWS_ALONG_MM * sin + JAWS_ACROSS_MM * cos)
    return all(any(abs(at[i] - centre[i]) >= BIN_OUTER_MM + reach[i] + CLEAR_MM for i in (0, 1))
               for centre in BINS.values())


def _anywhere(rng: random.Random) -> tuple[tuple[float, float, float], float]:
    """A tool point in the work area and a yaw, clear of the bins."""
    while True:
        at, yaw = tuple(rng.uniform(*limits) for limits in WORK_MM), _yaw(rng)
        if _clear_of_bins(at, yaw):
            return at, yaw


def _yaw(rng: random.Random) -> float:
    return rng.uniform(-b.MAX_YAW_DEG, b.MAX_YAW_DEG)


def _beside(rng: random.Random, blocks: dict, name: str) -> tuple[tuple[float, float, float], float] | None:
    """A tool point and yaw at table height just beside a block, as after a grasp that missed it: to the side
    of the jaws' line, so neither closing nor opening there touches it. None if that isn't clear of the other
    blocks and the bins, inside the work area."""
    x, y, turn = blocks[name]
    yaw = turn + rng.uniform(-5.0, 5.0)
    along, across = rng.uniform(-10.0, 10.0), rng.choice((-1, 1)) * rng.uniform(58.0, 72.0)
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    at = (x + along * cos - across * sin, y + along * sin + across * cos, b.GRASP_Z_MM)
    inside = all(low <= v <= high for v, (low, high) in zip(at, (WORK_X_MM, WORK_Y_MM)))
    apart = all(math.dist(at[:2], p[:2]) >= b.MIN_GAP_MM for n, p in blocks.items() if n != name)
    return (at, yaw) if inside and apart and _clear_of_bins(at, yaw) else None


def _start_pose(rng: random.Random, blocks: dict, mode: float) -> State | None:
    """One try at a start of the kind mode picks; None if there is no room for it."""
    outside = [n for n in blocks if not bin_of(blocks[n])]
    if 0.3 <= mode < 0.5:  # at table height beside a block: as often as not the scene a recovery starts in
        pose = _beside(rng, blocks, rng.choice(outside))
        return pose and State(*pose, b.CLOSED if mode < 0.45 else b.OPEN, None, blocks)
    state = State(*_anywhere(rng), b.OPEN, None, blocks)
    if mode < 0.3:
        held = rng.choice(outside)
        state = replace(state, grip=b.CLOSED, held=held)
        place = rng.random()
        if place < 0.3:  # over a bin, where opening is safe
            name = rng.choice([n for n in BINS if colour_of(held) not in _colours_in(state, n)])
            return replace(state, at=(*_slot(state, name), rng.uniform(*b.APPROACH_MM)), yaw=0.0)
        if place < 0.4:  # still at table height, where it was picked up
            x, y, yaw = blocks[held]
            return replace(state, at=(x, y, b.GRASP_Z_MM), yaw=yaw)
        return state
    if rng.random() < 0.4:
        x, y, _ = blocks[rng.choice(outside)]
        state = replace(state, at=(x, y, state.at[2]))
    # closed on nothing over the only colour out, no command about a block would be left
    elsewhere = any(not any(_over_block(state, n) for n in _outside(state, c))
                    for c in {colour_of(n) for n in outside})
    return replace(state, grip=b.CLOSED if mode < 0.65 and elsewhere else b.OPEN)


def start_state(seed: int) -> State:
    """Where a branch pair or an obedience run starts: high, low or at table height, over a block, beside one
    or neither, the gripper open, closed on nothing or holding a block."""
    rng = random.Random(f"start {seed}")
    mode = rng.random()
    for tries in itertools.count():
        if tries % 50 == 0:  # these blocks may leave no room for it
            blocks = _scene(rng, seed, 2, 0.2)
        state = _start_pose(rng, blocks, mode)
        if state and _clear_of_bins(state.at, state.yaw):
            return state


def _draw(state: State, rng: random.Random, moved: Collection[str] = ()) -> Command:
    """An allowed command, evenly by verb and then by target; a third of those about a block or bin pointed."""
    commands = []
    for c in allowed(state):
        # what the command would move
        takes = state.held or (c.target if c.verb in ("pick up", "put") else
                               _graspable(state) if c.verb == "close" else None)
        if not (takes and takes not in moved and len(moved) >= MOVED_MOST):
            commands.append(c)
    verb = rng.choice(sorted({c.verb for c in commands}))
    return _point(rng.choice([c for c in commands if c.verb == verb]), state, rng, farther=True, moved=moved)


def _point(command: Command, state: State, rng: random.Random, farther: bool = False,
           moved: Collection[str] = ()) -> Command:
    """Perhaps the pointed form; else the plain one, with the block it means. farther: a pointed command with
    two of the colour to choose mostly names the one a plain command wouldn't, so the point has to be read."""
    if rng.random() >= POINTED_P:
        return _resolve(command, state)
    if farther and command.verb in ("pick up", "put", "move above") and command.target != state.held:
        out = _outside(state, colour_of(command.target))
        if len(out) == 2:
            near = _nearest(out, state)
            far = next(n for n in out if n != near)
            name = far if rng.random() < FARTHER_P else near
            if command.verb == "move above" or name in moved or len(moved) < MOVED_MOST:
                command = replace(command, target=name)
    return replace(command, text=pointed(command, state))


def _plain(text: str) -> str:
    return re.sub(r" at \[\d+, \d+\]", "", text)


def _new_plan(start: State) -> tuple[b.Track, list]:
    return b.Track([(0.0, start.at, start.yaw, start.grip)]), []


def _finish(track: b.Track, spans: list, start: State, task: str | None = None) -> Plan:
    return Plan(track, spans, task, start, [s.text for s in spans])


def _sort_plan(seed: int, home) -> Plan:
    rng = random.Random(f"sort {seed}")
    blocks = _scene(rng, seed, 1, 0.25)
    at, yaw = tuple(home), b.HOME_YAW_DEG
    if rng.random() < b.VARIED_START_P:
        at, yaw = _anywhere(rng)
    state = start = State(at, yaw, b.OPEN, None, blocks)
    track, spans = _new_plan(start)
    clauses = []
    for _ in range(rng.randint(1, MOVED_MOST)):
        wanted = [(c, n) for c in b.COLOURS if _outside(state, c)
                  for n in BINS if c not in _colours_in(state, n)]
        if not wanted:
            break
        colour, bin_name = rng.choice(wanted)
        # the sentence can't say which of two, so it is always the nearest one
        name = _nearest(_outside(state, colour), state)
        put = _command("put the <colour> block in the <bin> bin", "put", name, colour, bin_name)
        clauses.append(put.text)
        # no pause between clauses: half the sort frames are trained on the whole sentence
        state = perform(track, spans, state, _point(put, state, rng), rng, hold=False)
    track.hold(GOAL_HOLD_S)
    spans[-1] = replace(spans[-1], end_s=track.t)
    return _finish(track, spans, start, ", then ".join(clauses))


def _branch_plan(seed: int) -> Plan:
    start = start_state(seed // 2)
    pair = random.Random(f"first {seed // 2}")
    first = _draw(start, pair)
    if seed % 2:  # pointed and plain forms of one command are the same command
        other = first
        while _plain(other.text) == _plain(first.text):
            other = _draw(start, pair)
        first = other
    rng = random.Random(f"branch {seed}")
    track, spans = _new_plan(start)
    moved = {start.held} - {None}
    state, command = start, first
    for i in range(count := rng.randint(3, 6)):
        state = perform(track, spans, state, command, rng)
        moved |= {state.held} - {None}
        if i < count - 1:
            previous = _plain(command.text)
            command = _draw(state, rng, moved)
            while _plain(command.text) == previous:
                command = _draw(state, rng, moved)
    return _finish(track, spans, start)


def _dry_run(track: b.Track, state: State, command: Command, rng: random.Random) -> b.Track:
    """The track a command would make, leaving rng to draw the same again."""
    drawn = rng.getstate()
    trial = b.Track(list(track.knots))
    perform(trial, [], state, command, rng)
    rng.setstate(drawn)
    return trial


def _switch_plan(seed: int) -> Plan:
    rng = random.Random(f"switch {seed}")
    style = ("block", "bin", "carry")[seed % 3]  # what changes: the block, its bin before or after the lift
    while True:
        blocks = _scene(rng, seed, 2, 0.15)
        state = State(*_anywhere(rng), b.OPEN, None, blocks)
        outside = [n for n in blocks if not bin_of(blocks[n])]
        in_bins = {colour_of(n) for n in blocks if bin_of(blocks[n])}
        free = [n for n in outside if colour_of(n) not in in_bins]  # either bin will do
        if style == "block" and len({colour_of(n) for n in outside}) >= 2:
            break
        if style != "block" and free:
            break
    old, new = rng.sample(list(BINS), 2)
    put = "put the <colour> block in the <bin> bin"
    if style == "block":
        verb, template = rng.choice((("pick up", "pick up the <colour> block"), ("put", put)))
        a = _nearest(_outside(state, colour_of(rng.choice(outside))), state)
        other = rng.choice([n for n in outside if colour_of(n) != colour_of(a)])
        bins = [rng.choice([n for n in BINS if colour_of(x) not in _colours_in(state, n)]) for x in (a, other)]
        commands = [_command(template, verb, x, colour_of(x), n) for x, n in zip((a, other), bins)]
    elif style == "bin":
        a = rng.choice(free)
        a = _nearest(_outside(state, colour_of(a)), state)
        commands = [_command(put, "put", a, colour_of(a), n) for n in (old, new)]
    else:
        a = rng.choice(free)
        state = replace(state, grip=b.CLOSED, held=a)
        over = "move over the <bin> bin"
        commands = [_command(over, "move over", old, bin_name=old),
                    rng.choice((_command(over, "move over", new, bin_name=new),
                                _command(put, "put", a, colour_of(a), new)))]
    start = state
    first = _point(commands[0], state, rng, farther=style == "block")
    track, spans = _new_plan(start)
    where_to_cut = rng.random()  # drawn first: the dry run and the run must draw the same
    trial = _dry_run(track, state, first, rng)
    if style == "carry":
        ticks = round((trial.t - GOAL_HOLD_S) * 10)
        cuts = [t / 10 for t in range(round(ticks * 0.3), round(ticks * 0.6) + 1)
                if not bin_of(trial.sample(t / 10)[0])]
    else:  # on the way to the block, before the jaws close
        closes = next(t for t, _, _, grip in trial.knots if grip == b.CLOSED)
        cuts = [t / 10 for t in range(10, round(closes * 10))]
    state = perform(track, spans, state, first, rng, cut_s=cuts[int(where_to_cut * len(cuts))])
    second = commands[1]
    if second.verb != "move over" and state.held is None:  # plain means the nearest from here
        second = replace(second, target=_nearest(_outside(state, _colour_in(second.text)), state))
    perform(track, spans, state, _point(second, state, rng, farther=style == "block"), rng)
    return _finish(track, spans, start)


def _recover_plan(seed: int) -> Plan:
    """The jaws just closed on nothing beside a block; the missed approach itself is not shown."""
    rng = random.Random(f"recover {seed}")
    pose = None
    while not pose:
        blocks = _scene(rng, seed, 1, 0.15)
        name = rng.choice([n for n in blocks if not bin_of(blocks[n])])
        pose = _beside(rng, blocks, name)
    at, yaw = pose
    state = start = State(at, yaw, b.CLOSED, None, blocks)
    track, spans = _new_plan(start)
    state = perform(track, spans, state, _command("open the gripper", "open"), rng)
    state = perform(track, spans, state, _command("move up", "move up"), rng)
    pick = _command("pick up the <colour> block", "pick up", name, colour_of(name))
    perform(track, spans, state, _point(pick, state, rng), rng)
    return _finish(track, spans, start)


def episode_plan(kind: str, seed: int, home: Sequence[float]) -> Plan:
    """One demo of a kind: "sort", "branch", "switch" or "recover". The arm must be put at the plan's start;
    only sort can start at home, the tool point of the arm's own."""
    if kind == "sort":
        return _sort_plan(seed, home)
    return {"branch": _branch_plan, "switch": _switch_plan, "recover": _recover_plan}[kind](seed)
