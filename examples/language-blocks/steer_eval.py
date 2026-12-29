"""Test a vla:controller on following steer.py's commands, in the steerable scene.

Usage: uv run python examples/language-blocks/steer_eval.py <address> <key-id> <key> --controller <name>
       --test obey|recover|long [--condition ...] [--seeds 30000-30047]

obey: one start pose, one command; does the right thing within 4 s. recover: the jaws start closed on nothing;
the named block is lifted within 30 s. long: six blocks into two bins within 180 s. Without --condition all of
the test's conditions run, and without --seeds each on its own seeds; the runs are shuffled. A script gives the
commands and judges them, both from the simulator's true state.

Per run: put the scene in its start state (steer_expert.set_up), start the controller, watch, stop it. Times count
from the controller's first streamed point. Appends to steer-<controller>-<test>.jsonl next to this script; runs
already there without an error are skipped, and three runs with an error in a row stop the script. The address
and keys can also come from VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY."""

from __future__ import annotations

import argparse
import asyncio
import functools
import itertools
import math
import random
import sys
import traceback
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.services.generic import Generic as GenericService
from viam.services.motion import MotionClient

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b
import steer
import steer_expert

HERE = Path(__file__).parent
OBEY_SEEDS, EXTRA_SEEDS = range(30000, 30048), range(30100, 30120)
RECOVER_SEEDS, LONG_SEEDS = range(31000, 31048), range(32000, 32048)
# test -> condition -> the seeds it runs on
TESTS = {"obey": {"move": OBEY_SEEDS, "block": OBEY_SEEDS, "jaws_or_bin": OBEY_SEEDS,
                  "still": EXTRA_SEEDS, "point": EXTRA_SEEDS},
         "recover": {"none": RECOVER_SEEDS, "commands": RECOVER_SEEDS},
         "long": {"full": LONG_SEEDS, "blocks": LONG_SEEDS, "blocks_recover": LONG_SEEDS}}
LIMIT_S = {"obey": 4.0, "recover": 30.0, "long": 180.0}
READY_S = 180.0  # for the policy to load and stream its first point
POLL_S = 0.1
REST_S = 1.0  # long: watched after the stop, for a released block to land
MIN_TRAVEL_MM, ANGLE_DEG, STILL_MM = 40.0, 45.0, 20.0
NEAR_MM = 60.0  # a target nearer than this (sideways) gives no direction to move in, so it isn't drawn
UNDER_MM = 25.0  # the tool starts over a block this near: moving has no angle to it, so it isn't compared
# what a command is preferred to have when it is drawn: the named block this far in angle from other colours, a
# direction this much room
CLEAR_DEG, ROOM_MM = 20.0, 60.0
HELD = "held"  # Recovery.step: the caller's command is due, and the gripper holds something
NEXT_SEED = 100_000  # where a seed's own start state can't take its commands: start_state(seed + k * this)
FOLLOW_S = 5.0  # a recovery command that hasn't finished is followed by the next after this
TOP_MM = steer.WORK_Z_MM[1] - 10  # "move up" has finished here
EMPTY_S = 3.0  # long: closed on nothing this long starts a recovery
CLOSING_BELOW = 90.0  # percent open: under it the jaws are closed, as eval.py
OPEN_ABOVE = 90.0  # as steer.done's "open the gripper"


class RunError(Exception):
    """The run says nothing about the policy: it is left out of the results and run again."""


# -- what each seed is asked ------------------------------------------------------------


def _colour(command: steer.Command) -> str:
    return next(c for c in b.COLOURS if f"{c} block" in command.text)


def _bin(command: steer.Command) -> str:
    return next(n for n in steer.BINS if f"{n} bin" in command.text)


def _about_bin(command: steer.Command, state: steer.State) -> bool:
    """Whether the arm's first move for it is to a bin: move over, and put with the block already held."""
    return command.verb == "move over" or (command.verb == "put" and command.target == state.held)


def _named(command: steer.Command, blocks: Sequence[str]) -> set[str]:
    """Which of these blocks a command about one means: the one pointed at, else any of its colour."""
    if " at [" in command.text:
        return {command.target}
    return {n for n in blocks if steer.colour_of(n) == _colour(command)}


def _on_table(state: steer.State) -> dict:
    return {n: p[:2] for n, p in state.blocks.items() if n != state.held and not steer.bin_of(p)}


def _offered(state: steer.State) -> list[steer.Command]:
    """steer.allowed, less what commands.json says not to send and targets too near to move towards."""

    def near(command: steer.Command) -> bool:
        # already over the bin it is to put the held block in: there is nowhere to go, and opening would do it
        if command.verb == "put" and _about_bin(command, state) and steer.bin_of(state.at) == _bin(command):
            return True
        if _about_bin(command, state):
            places = [steer.BINS[_bin(command)]]
        elif command.verb in ("pick up", "put", "move above"):
            table = _on_table(state)
            places = [table[n] for n in _named(command, table) if n in table]
        else:
            return False
        return any(math.dist(state.at[:2], p) < NEAR_MM for p in places)

    return [c for c in steer.allowed(state)
            if not near(c) and not (c.verb == "close" and state.at[2] < b.LOW_MM - 1e-6)]


def _angle(a: Sequence[float], z: Sequence[float]) -> float:
    """Degrees between two sideways directions."""
    return math.degrees(abs(math.atan2(a[0] * z[1] - a[1] * z[0], a[0] * z[0] + a[1] * z[1])))


def _off(at: Sequence[float], one: Sequence[float], two: Sequence[float]) -> float:
    """Degrees between the ways from at to two places."""
    return _angle([one[0] - at[0], one[1] - at[1]], [two[0] - at[0], two[1] - at[1]])


def _clear(state: steer.State, command: steer.Command) -> bool:
    """Whether moving towards a command's block can't be taken for anything else: the block stands CLEAR_DEG from
    every other colour as seen from the tool, and no other block is just far enough off to be compared but too
    near to be asked for. True of every command not about a block on the table."""
    if command.verb not in ("pick up", "put", "move above") or command.target == state.held:
        return True
    table = _on_table(state)
    named = _named(command, table)
    away = {n: math.dist(state.at[:2], p) for n, p in table.items()}
    return (not any(UNDER_MM <= away[n] < NEAR_MM for n in table if n not in named)
            and all(_off(state.at, table[n], table[m]) >= CLEAR_DEG
                    for n in named for m in table
                    if away[m] > UNDER_MM and steer.colour_of(m) != steer.colour_of(n)))


def _one_motion(block: steer.Command, jaws: steer.Command) -> bool:
    """Whether one motion would pass both."""
    return block.verb == "put" and jaws.verb == "move over" and _bin(block) == jaws.target


def _by_type(state: steer.State) -> tuple[list[steer.Command], list[steer.Command], list[steer.Command]]:
    """The offered commands of obey's three types: move, block, jaws_or_bin."""
    offered = _offered(state)
    return tuple([c for c in offered if c.verb in verbs] for verbs in
                 (steer.DIRECTIONS, ("pick up", "put", "move above"), ("open", "close", "move over")))


def _takes_all_three(state: steer.State) -> bool:
    move, block, jaws = _by_type(state)
    return bool(move) and any(not _one_motion(x, y) for x in block for y in jaws)


def _shift(chosen: dict[int, str], options: dict[int, list[str]]) -> bool:
    """Moves one run of a verb asked often to one asked at least two times less, through other seeds if need
    be; False if that can't be done."""
    counts = {v: 0 for v in itertools.chain(*options.values())} | Counter(chosen.values())
    for most in sorted(counts, key=lambda v: (-counts[v], v)):
        paths = {most: []}  # verb -> the (seed, new verb) changes that hand it one of most's
        queue = [most]
        for verb in queue:
            for seed, other in ((s, o) for s, v in chosen.items() if v == verb for o in options[s]):
                if other in paths:
                    continue
                paths[other] = [*paths[verb], (seed, other)]
                if counts[other] <= counts[most] - 2:
                    chosen.update(paths[other])
                    return True
                queue.append(other)
    return False


def _balanced(options: dict[int, list[str]], rng: random.Random) -> dict[int, str]:
    """A verb for every seed out of those it can take, each verb as equally often as that allows."""
    chosen = {seed: rng.choice(sorted(verbs)) for seed, verbs in options.items()}
    while _shift(chosen, options):
        pass
    return chosen


@functools.cache
def _obey_cases() -> dict[tuple[int, str], tuple[steer.State, steer.Command]]:
    """One start state and three commands for each of OBEY_SEEDS: the seed's own start state if it takes a
    command of each type, else another's. Within a type the verbs are asked as equally often as the poses allow."""
    rng = random.Random("obey")
    states = {seed: next(s for k in itertools.count()
                         if _takes_all_three(s := steer.start_state(seed + k * NEXT_SEED)))
              for seed in OBEY_SEEDS}
    commands = {seed: _by_type(state) for seed, state in states.items()}

    directions = {}
    for seed, (move, _, _) in commands.items():
        roomy = [c.verb for c in move if steer._room(states[seed], c.verb) >= ROOM_MM]
        directions[seed] = roomy or [c.verb for c in move]
    moves = _balanced(directions, rng)

    pairs = {seed: [(x, y) for x in block for y in jaws if not _one_motion(x, y)]
             for seed, (_, block, jaws) in commands.items()}
    for seed, mine in pairs.items():
        pairs[seed] = [p for p in mine if _clear(states[seed], p[0])] or mine
    blocks = _balanced({seed: sorted({x.verb for x, _ in mine}) for seed, mine in pairs.items()}, rng)
    pairs = {seed: [p for p in mine if p[0].verb == blocks[seed]] for seed, mine in pairs.items()}

    verbs = {seed: sorted({y.verb for _, y in mine}) for seed, mine in pairs.items()}
    # jaws closed on nothing would else say "open": half of those poses are asked for a bin
    closed = [seed for seed, s in states.items()
              if s.grip == b.CLOSED and not s.held and {"open", "move over"} <= set(verbs[seed])]
    for i, seed in enumerate(rng.sample(closed, len(closed))):
        verbs[seed] = ["open" if i % 2 else "move over"]
    jaws = _balanced(verbs, rng)

    cases = {}
    for seed, state in states.items():
        pick = random.Random(f"obey {seed}")
        move = next(c for c in commands[seed][0] if c.verb == moves[seed])
        mine = [p for p in pairs[seed] if p[1].verb == jaws[seed]]
        block = pick.choice(list({x.text: x for x, _ in mine}.values()))
        other = pick.choice([y for x, y in mine if x.text == block.text])
        for condition, command in (("move", move), ("block", block), ("jaws_or_bin", other)):
            cases[seed, condition] = state, command
    return cases


def _point_case(seed: int) -> tuple[steer.State, steer.Command]:
    """A command pointing at one of two blocks of a colour: the farther on even seeds, else the nearer, if the
    pose has it."""
    rng = random.Random(f"point {seed}")
    for k in itertools.count():
        state = steer.start_state(seed + k * NEXT_SEED)
        choices = []
        for command in _offered(state):
            if command.verb not in ("pick up", "put", "move above") or command.target == state.held:
                continue
            two = [n for n, p in state.blocks.items()
                   if steer.colour_of(n) == _colour(command) and n != state.held and not steer.bin_of(p)]
            text = steer.pointed(command, state)
            # the two in different directions, or moving at the other one would pass too
            apart = len(two) == 2 and _angle(*([p - q for p, q in zip(state.blocks[n][:2], state.at)]
                                                 for n in two)) >= ANGLE_DEG
            if apart and " at [" in text:
                farther = math.dist(state.at[:2], state.blocks[command.target][:2]) == max(
                    math.dist(state.at[:2], state.blocks[n][:2]) for n in two)
                choices.append((farther, steer.Command(text, command.kind, command.verb, command.target)))
        if choices:
            choices = [(f, c) for f, c in choices if _clear(state, c)] or choices
            wanted = [c for farther, c in choices if farther == (seed % 2 == 0)] or [c for _, c in choices]
            verb = rng.choice(sorted({c.verb for c in wanted}))
            return state, rng.choice([c for c in wanted if c.verb == verb])


def obey_case(seed: int, condition: str) -> tuple[steer.State, steer.Command]:
    if condition == "still":
        return steer.start_state(seed), steer.Command("hold still", "goal", "hold still", None)
    if condition == "point":
        return _point_case(seed)
    return _obey_cases()[seed, condition]


def long_case(seed: int) -> tuple[dict, list[tuple[str, str]]]:
    """(the six blocks' layout, the six (colour, bin) clauses in the order asked)."""
    clauses = list(itertools.product(b.COLOURS, steer.BINS))
    return steer.layout(seed), random.Random(f"long {seed}").sample(clauses, len(clauses))


def put_text(colour: str, bin_name: str) -> str:
    return f"put the {colour} block in the {bin_name} bin"


def long_instruction(clauses: Sequence[tuple[str, str]]) -> str:
    """As the sort demos' task sentence."""
    return ", then ".join(put_text(*c) for c in clauses)


# -- the rules -----------------------------------------------------------------------------


def _mm(position: Sequence[float]) -> list[float]:
    return [v * 1000 for v in position]


def obeyed(command: steer.Command, state: steer.State, positions: dict, start: b.Point, end: b.Point,
           furthest_mm: float, was_done: bool) -> bool:
    """Whether a run did what was asked. positions: the props' true places (metres) at the start. start, end:
    the tool's, mm, at the start and the end of the window; furthest_mm: the farthest it got from start.
    was_done: steer.done held during the window."""
    verb = command.verb
    moved = [e - s for e, s in zip(end, start)]
    if verb == "hold still":
        return furthest_mm < STILL_MM
    if verb in steer.DIRECTIONS:
        axis, sign = steer.DIRECTIONS[verb]
        travel = math.hypot(*moved)
        return travel >= MIN_TRAVEL_MM and sign * moved[axis] >= travel * math.cos(math.radians(ANGLE_DEG))
    if was_done or verb in ("open", "close"):
        return was_done
    if math.hypot(*moved[:2]) < MIN_TRAVEL_MM:
        return False
    if _about_bin(command, state):
        places, named = steer.BINS, {_bin(command)}
    else:
        places = {n: _mm(p)[:2] for n, p in positions.items() if n != state.held and steer.where(p) == "table"}
        places = {n: p for n, p in places.items() if math.dist(p, start[:2]) > UNDER_MM}
        named = _named(command, places)

    def off(name: str) -> float:
        return _angle(moved, [p - s for p, s in zip(places[name], start)])

    best = min(places, key=off, default=None)
    return best in named and off(best) <= ANGLE_DEG


def placed(positions: dict, holding: bool, tool: Sequence[float]) -> set[tuple[str, str]]:
    """The (colour, bin) places filled: a second block of a colour in one bin adds nothing."""
    return {(steer.colour_of(n), steer.where(p)) for n, p in positions.items()
            if steer.where(p) in steer.BINS and not (holding and math.dist(_mm(p), tool) < steer_expert.HELD_MM)}


# -- the script of one run ------------------------------------------------------------------


@dataclass
class Seen:
    positions: dict  # prop -> [x, y, z] in metres
    holding: bool
    opening: float | None  # 0 to 100
    tool: b.Point  # mm

    @property
    def empty(self) -> bool:
        """Closed on nothing; one reading of this proves nothing."""
        return not self.holding and self.opening is not None and self.opening < CLOSING_BELOW


class Trial:
    """What one run says and when. begin() gets the scene set up in self.start and gives the first instruction;
    step() gets every reading, t seconds after the first streamed point, and gives the next one, or None; it
    sets ended to stop before the time limit; score() fills the row."""

    start: steer.State
    ended = ""

    def __init__(self) -> None:
        self.empty_since: float | None = None
        self.empties = 0  # readings in a row closed on nothing
        self.holds = self.frees = 0  # readings in a row holding something, and not

    def watch_jaws(self, t: float, seen: Seen) -> None:
        self.empties = self.empties + 1 if seen.empty else 0
        self.holds = self.holds + 1 if seen.holding else 0
        self.frees = 0 if seen.holding else self.frees + 1
        self.empty_since = None if not seen.empty else t if self.empty_since is None else self.empty_since


class Obey(Trial):
    def __init__(self, seed: int, condition: str) -> None:
        super().__init__()
        self.start, self.command = obey_case(seed, condition)

    def begin(self, seen: Seen) -> str:
        self.positions, self.first = seen.positions, seen.tool
        self.last, self.furthest, self.dones = seen.tool, 0.0, 0
        return self.command.text

    def step(self, t: float, seen: Seen) -> None:
        self.last = seen.tool
        self.furthest = max(self.furthest, math.dist(seen.tool, self.first))
        # a direction and "hold still" are judged on the travel; the rest have an end that can be seen
        if self.command.verb not in (*steer.DIRECTIONS, "hold still"):
            now = steer.done(self.command, self.start, seen.positions, seen.holding, seen.opening, seen.tool)
            self.dones = self.dones + 1 if now else 0
            if self.dones == 2:  # one reading of the jaws can be wrong
                self.ended = "done"

    def score(self, row: dict, seen: Seen, earlier: Seen) -> None:
        row |= {"verb": self.command.verb, "travel_mm": round(math.dist(self.last, self.first), 1)}
        row["success"] = obeyed(self.command, self.start, self.positions, self.first, self.last, self.furthest,
                                self.ended == "done")


class Recovery:
    """open the gripper, move up, then whatever the caller sends: each once the last has finished or after
    FOLLOW_S."""

    FIRST = "open the gripper"

    def __init__(self, t: float) -> None:
        self.sent, self.up, self.finished = t, False, 0

    def step(self, t: float, seen: Seen, jaws: Trial) -> str | None:
        """The next instruction; "" when it is time for the caller's, or HELD if the gripper then holds something;
        None to wait. jaws: the trial's readings in a row."""
        now = seen.tool[2] >= TOP_MM if self.up else not seen.holding and (seen.opening or 0) > OPEN_ABOVE
        self.finished = self.finished + 1 if now else 0
        if self.finished < 2 and t - self.sent < FOLLOW_S - 1e-6:
            return None
        if not self.up:
            self.sent, self.up, self.finished = t, True, 0
            return "move up"
        if jaws.empties >= 2:  # still closed: a pick up or put now is on commands.json's do_not_send
            self.sent, self.up, self.finished = t, False, 0
            return self.FIRST
        return HELD if jaws.holds >= 2 else "" if jaws.frees >= 2 else None


class Recover(Trial):
    def __init__(self, seed: int, condition: str) -> None:
        super().__init__()
        plan = steer.episode_plan("recover", seed, (0.0, 0.0, 0.0))  # its start doesn't depend on home
        target = plan.spans[-1].command.target
        self.start = plan.start
        self.pick = steer.Command(f"pick up the {steer.colour_of(target)} block", "goal", "pick up", target)
        self.recovery = Recovery(0.0) if condition == "commands" else None
        self.lifted = 0

    def begin(self, seen: Seen) -> str:
        return Recovery.FIRST if self.recovery else self.pick.text

    def step(self, t: float, seen: Seen) -> str | None:
        self.watch_jaws(t, seen)
        now = steer.done(self.pick, self.start, seen.positions, seen.holding, seen.opening, seen.tool)
        self.lifted = self.lifted + 1 if now else 0
        if self.lifted == 2:
            self.ended = "success"
        elif self.recovery:
            text = self.recovery.step(t, seen, self)
            if text == "":
                self.recovery = None
                return self.pick.text
            return None if text == HELD else text  # never "pick up" to a full gripper

    def score(self, row: dict, seen: Seen, earlier: Seen) -> None:
        row["success"] = self.ended == "success"


class Long(Trial):
    def __init__(self, seed: int, condition: str, home: b.Point) -> None:
        super().__init__()
        blocks, self.clauses = long_case(seed)
        self.start = steer.State(home, b.HOME_YAW_DEG, b.OPEN, None, blocks)
        self.condition = condition
        self.index = 0  # of the clause being asked
        self.closed: set[int] = set()  # clauses finished or given up, not to be asked again
        self.over_readings = 0
        self.recovery: Recovery | None = None
        self.recoveries = 0

    def begin(self, seen: Seen) -> str:
        if self.condition == "full":
            return long_instruction(self.clauses)
        return self._ask(seen)

    def _where(self, seen: Seen, colour: str) -> dict[str, str]:
        return {n: steer.where(p) for n, p in seen.positions.items() if steer.colour_of(n) == colour}

    def _send(self, i: int, seen: Seen, held: str | None = None) -> str:
        """The put of clause i, and what it takes to tell when it has ended."""
        colour, bin_name = self.clauses[i]
        self.index, self.over_readings, self.was = i, 0, self._where(seen, colour)
        text = put_text(colour, bin_name)
        present = {n: (*_mm(p)[:2], 0.0) for n, p in seen.positions.items() if steer.where(p) != "lost"}
        before = steer.State(seen.tool, 0.0, b.CLOSED if held else b.OPEN, held, present)
        self.command = steer.Command(text, "goal", "put", held), before
        return text

    def _ask(self, seen: Seen) -> str | None:
        """The put of the first clause that can still be asked: not finished or given up, its bin doesn't hold
        the colour and a block of it is on the table. Ends the run if there is none."""
        for i, (colour, bin_name) in enumerate(self.clauses):
            where = self._where(seen, colour).values()
            if i not in self.closed and bin_name not in where and "table" in where:
                return self._send(i, seen)
        self.ended = "complete"
        return None

    def _put_held(self, seen: Seen) -> str:
        """The put for the block the gripper holds, the only safe way to be rid of it: the clause being asked if
        that is its colour, else another of it still open, else the one given up, into the bin without it."""
        held = min(seen.positions, key=lambda n: math.dist(_mm(seen.positions[n]), seen.tool))
        colour = steer.colour_of(held)
        filled = {w for n, w in self._where(seen, colour).items() if n != held}
        mine = [i for i, (c, bin_name) in enumerate(self.clauses) if c == colour and bin_name not in filled]
        return self._send(min(mine, key=lambda i: (i in self.closed, i != self.index, i)), seen, held)

    def _spoiled(self, seen: Seen) -> bool:
        """A block of the colour asked for has gone into the other bin, or off the table, since it was asked."""
        bin_name = self.clauses[self.index][1]
        return any(steer.where(seen.positions[n]) not in (was, bin_name, "table") for n, was in self.was.items())

    def step(self, t: float, seen: Seen) -> str | None:
        self.watch_jaws(t, seen)
        if self.condition == "full":
            done = not seen.holding and len(placed(seen.positions, False, seen.tool)) == len(self.clauses)
            self.over_readings = self.over_readings + 1 if done else 0
            if self.over_readings == 2:
                self.ended = "complete"
            return None
        if self.recovery:
            text = self.recovery.step(t, seen, self)
            if text not in ("", HELD):
                return text
            self.recovery = None
            if self._spoiled(seen):
                self.closed.add(self.index)
            return self._put_held(seen) if text == HELD else self._ask(seen)
        if (self.condition == "blocks_recover" and self.empties >= 2
                and t - self.empty_since >= EMPTY_S - 1e-6):
            self.recovery, self.recoveries = Recovery(t), self.recoveries + 1
            return Recovery.FIRST
        command, before = self.command
        over = not seen.holding and (
            self._spoiled(seen)
            or steer.done(command, before, seen.positions, False, seen.opening, seen.tool))
        self.over_readings = self.over_readings + 1 if over else 0
        # nothing new is sent to jaws closed on nothing
        if self.over_readings >= 2 and not seen.empty:
            self.closed.add(self.index)
            return self._ask(seen)

    def score(self, row: dict, seen: Seen, earlier: Seen) -> None:
        holding = seen.holding or earlier.holding  # one reading can miss a held block
        filled = placed(seen.positions, holding, seen.tool)
        held = [n for n, p in seen.positions.items()
                if holding and math.dist(_mm(p), seen.tool) < steer_expert.HELD_MM]
        where = [steer.where(p) for n, p in seen.positions.items() if n not in held]
        row |= {"placed": len(filled), "wrong_bin": sum(w in steer.BINS for w in where) - len(filled),
                "lost": where.count("lost"), "recoveries": self.recoveries,
                "success": len(filled) == len(self.clauses)}


# -- the runs ----------------------------------------------------------------------------


async def episode(robot, controller_name: str, test: str, seed: int, condition: str, clock: b.Clock,
                  args) -> dict:
    world = Generic.from_robot(robot, "sim-world")
    gripper = Gripper.from_robot(robot, "pick-gripper")
    motion = MotionClient.from_robot(robot, "builtin")
    controller = GenericService.from_robot(robot, controller_name)
    row = {"controller": controller_name, "test": test, "condition": condition, "seed": seed, "success": False,
           "ended": "error", "seconds": 0.0, "error": "", "last_error": "", "commands": []}
    first_point = None  # when the controller first streamed one
    script = asyncio.current_task()

    async def observe() -> Seen:
        positions, holding, opening = await b.bounded(steer_expert.look(world, gripper))
        return Seen(positions, holding, opening, await b.bounded(steer_expert.tool_at(motion)))

    async def stop_controller() -> None:
        try:
            await b.bounded(controller.do_command({"command": "stop"}))
        except Exception as e:  # still running: what happens next isn't this seed's outcome
            why = f"stop failed: {b.scrub(e, args)}"
            row["error"] = row["error"] or why
            if script.cancelling():  # no row will say so
                print(f"{why}. THE CONTROLLER MAY STILL BE DRIVING", flush=True)

    try:
        await b.bounded(controller.do_command({"command": "stop"}))  # a run left over from a stopped script
        await b.bounded(motion.do_command({"teleop_stop": True}))
        if test == "long":  # from the arm's home, as the full-task demos can
            pose = await steer_expert.home_pose(robot, clock)
            trial = Long(seed, condition, (pose.x, pose.y, pose.z))
        else:
            trial = (Obey if test == "obey" else Recover)(seed, condition)
        await steer_expert.set_up(robot, trial.start, clock)
        seen = earlier = await observe()
        first = trial.begin(seen)
        row["commands"].append({"text": first, "seconds": 0.0})
        began = clock.monotonic()
        await b.bounded(controller.do_command({"command": "start", "task": first}))
        while True:
            await clock.sleep(POLL_S)
            status = await b.bounded(controller.do_command({"command": "status"}))
            state = status.get("state")
            row["last_error"] = b.scrub(status.get("last_error", ""), args)
            if first_point is None and status.get("stream_points_sent", 0) > 0:
                first_point = clock.monotonic()
            if state == "error":
                if first_point is None:
                    raise RunError(f"controller never ran: {row['last_error']}")
                row["ended"] = "controller_error"
                break
            if state not in ("waiting_for_policy", "running"):
                raise RunError(f"the controller is {state}: something else stopped it")
            if first_point is None:
                if clock.monotonic() - began > READY_S:
                    raise RunError(f"the controller had streamed no point after {READY_S:.0f} s")
                continue
            seen = await observe()
            t = clock.monotonic() - first_point
            text = trial.step(t, seen)
            if trial.ended:
                row["ended"] = trial.ended
                break
            if t >= LIMIT_S[test] - 1e-6:
                row["ended"] = "timeout"
                break
            if text:
                try:
                    await b.bounded(controller.do_command({"command": "set_instruction", "text": text}))
                except Exception:  # refused because the run has just failed is the run's outcome
                    status = await b.bounded(controller.do_command({"command": "status"}))
                    if status.get("state") != "error":
                        raise
                    row["ended"], row["last_error"] = "controller_error", b.scrub(status.get("last_error", ""), args)
                    break
                row["commands"].append({"text": text, "seconds": round(t, 1)})
    except RunError as e:
        row["error"] = str(e)
    except Exception as e:  # this run's error; the next one still runs
        row["error"] = b.scrub(e, args)
    finally:
        if first_point is not None:
            row["seconds"] = round(clock.monotonic() - first_point, 1)
        await b.finish(stop_controller())
    if not row["error"]:
        try:
            if test == "long":  # scored at rest
                for _ in range(round(REST_S / POLL_S)):
                    await clock.sleep(POLL_S)
                    earlier, seen = seen, await observe()
            trial.score(row, seen, earlier)
            if row["ended"] == "controller_error" and test != "long":  # long scores what was placed by then
                row["success"] = False
        except Exception as e:
            row["error"], row["ended"] = b.scrub(e, args), "error"
    return row


def runs(args: argparse.Namespace) -> list[tuple[int, str]]:
    """Every (seed, condition) asked for, shuffled, the same way each time."""
    todo = [(seed, c) for c in args.condition for seed in (b.seeds(args.seeds) if args.seeds else TESTS[args.test][c])]
    random.Random(f"runs {args.test}").shuffle(todo)
    return todo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b.add_connection_args(p)
    p.add_argument("--controller", required=True)
    p.add_argument("--test", required=True, choices=TESTS)
    p.add_argument("--condition", nargs="+", help="default: all of the test's")
    p.add_argument("--seeds", help="default: each condition's own")
    a = p.parse_args(argv)
    b.check_connection_args(p, a)
    conditions = TESTS[a.test]
    a.condition = a.condition or list(conditions)
    if unknown := [c for c in a.condition if c not in conditions]:
        p.error(f"--test {a.test} has no condition {unknown[0]}: give {', '.join(conditions)}")
    if a.test == "obey" and a.seeds:  # the commands are drawn over the whole set
        for c in a.condition:
            if any(seed not in conditions[c] for seed in b.seeds(a.seeds)):
                p.error(f"obey's {c} runs on seeds {conditions[c][0]}-{conditions[c][-1]}")
    return a


async def run(robot, args: argparse.Namespace, out_dir: Path, clock: b.Clock) -> None:
    out = out_dir / f"steer-{args.controller}-{args.test}.jsonl"
    done = {(r["seed"], r["condition"]) for r in b.read_rows(out) if not r["error"]}
    asked = runs(args)
    todo = [r for r in asked if r not in done]
    if len(todo) < len(asked):
        print(f"{len(asked) - len(todo)} run(s) already in {out.name}, not run again: move the file away to "
              "measure a retrained model", flush=True)
    wins = errors = in_a_row = 0
    for n, (seed, condition) in enumerate(todo, 1):
        b.stop_if_cancelled()
        row = await episode(robot, args.controller, args.test, seed, condition, clock, args)
        b.stop_if_cancelled()
        b.append_row(out, row)
        wins, errors = wins + row["success"], errors + bool(row["error"])
        score = f" {row['placed']}/6" if "placed" in row else ""
        print(f"{n}/{len(todo)} seed {seed} {condition}: {'ok' if row['success'] else 'FAIL'} {row['ended']}{score} "
              f"{row['seconds']} s {row['error']}", flush=True)
        in_a_row = in_a_row + 1 if row["error"] else 0
        if in_a_row == b.FAILURES_IN_A_ROW:
            sys.exit(f"stopped after {n} of {len(todo)} run(s): {in_a_row} runs in a row had an error. Fix it and "
                     f"run the same command again; finished runs are skipped. Last: {row['error']}")
    print(f"{args.controller} {args.test}, this time: {wins}/{len(todo) - errors}, {errors} error(s) to rerun. "
          f"Results: steer_report.py {out}")


async def main() -> None:
    args = parse_args()
    signalled = b.cancel_on_signals()
    robot = await b.connect(args)
    try:
        await run(robot, args, HERE, b.Clock())
    except asyncio.CancelledError:
        if not signalled:
            raise
        sys.exit(f"stopped by {signalled[0]}")
    except Exception:
        sys.exit(b.scrub(traceback.format_exc(), args))
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
