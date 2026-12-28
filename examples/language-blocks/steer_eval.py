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


def _offered(state: steer.State) -> list[steer.Command]:
    """steer.allowed, less what commands.json says not to send and targets too near to move towards."""

    def near(command: steer.Command) -> bool:
        if command.verb == "move over":
            places = [steer.BINS[command.target]]
        elif command.verb in ("pick up", "put", "move above") and command.target != state.held:
            places = [p[:2] for n, p in state.blocks.items()
                      if steer.colour_of(n) == _colour(command) and n != state.held and not steer.bin_of(p)]
        else:
            return False
        return any(math.dist(state.at[:2], p) < NEAR_MM for p in places)

    return [c for c in steer.allowed(state)
            if not near(c) and not (c.verb == "close" and state.at[2] < b.LOW_MM - 1e-6)]


def _verbs(state: steer.State) -> set[str]:
    """The verbs obey can ask for here. put counts as a block command, so only with nothing held."""
    return {c.verb for c in _offered(state) if not (c.verb == "put" and state.held)}


@functools.cache
def _obey_cases() -> dict[tuple[int, str], tuple[steer.State, steer.Command]]:
    """One start state and three commands for each of OBEY_SEEDS, each verb asked equally often. pick up and put
    need open, empty jaws and open needs closed ones, which fixes what goes with what; a seed whose own start
    state can't take any combination still wanted gets another."""
    pairs = Counter({("move above", "open"): 16, ("pick up", "close"): 8, ("pick up", "move over"): 8,
                     ("put", "close"): 8, ("put", "move over"): 8})  # (block, jaws_or_bin)
    directions = Counter(dict.fromkeys(steer.DIRECTIONS, len(OBEY_SEEDS) // len(steer.DIRECTIONS)))
    cases = {}

    def take(seed: int, state: steer.State) -> bool:
        verbs, rng = _verbs(state), random.Random(f"obey {seed}")
        pair = [p for p in pairs if pairs[p] and set(p) <= verbs]
        direction = [d for d in directions if directions[d] and d in verbs]
        if not (pair and direction):
            return False
        # the most wanted, so the last seeds are not left with what is rare
        pair = max(rng.sample(pair, len(pair)), key=pairs.__getitem__)
        direction = max(rng.sample(direction, len(direction)), key=directions.__getitem__)
        pairs[pair] -= 1
        directions[direction] -= 1
        offered = _offered(state)
        for condition, verb in zip(("move", "block", "jaws_or_bin"), (direction, *pair)):
            command = rng.choice(list({c.text: c for c in offered if c.verb == verb}.values()))
            cases[seed, condition] = state, command
        return True

    left = [seed for seed in OBEY_SEEDS if not take(seed, steer.start_state(seed))]
    for seed in left:
        next(k for k in itertools.count(1) if take(seed, steer.start_state(seed + k * NEXT_SEED)))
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


def _angle(a: Sequence[float], z: Sequence[float]) -> float:
    """Degrees between two sideways directions."""
    return math.degrees(abs(math.atan2(a[0] * z[1] - a[1] * z[0], a[0] * z[0] + a[1] * z[1])))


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
    if verb == "move over":
        places, named = steer.BINS, {command.target}
    else:
        places = {n: _mm(p)[:2] for n, p in positions.items() if n != state.held and steer.where(p) == "table"}
        named = ({command.target} if " at [" in command.text else
                 {n for n in places if steer.colour_of(n) == _colour(command)})

    def off(name: str) -> float:
        return _angle(moved, [p - s for p, s in zip(places[name], start)])

    best = min(places, key=off)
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

    def watch_jaws(self, t: float, seen: Seen) -> None:
        self.empties = self.empties + 1 if seen.empty else 0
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

    def score(self, row: dict, seen: Seen) -> None:
        row |= {"verb": self.command.verb, "travel_mm": round(math.dist(self.last, self.first), 1)}
        row["success"] = obeyed(self.command, self.start, self.positions, self.first, self.last, self.furthest,
                                self.ended == "done")


class Recovery:
    """open the gripper, move up, then whatever the caller sends: each once the last has finished or after
    FOLLOW_S."""

    FIRST = "open the gripper"

    def __init__(self, t: float) -> None:
        self.sent, self.up, self.finished = t, False, 0

    def step(self, t: float, seen: Seen, empties: int) -> str | None:
        """The next instruction; "" when it is time for the caller's; None to wait."""
        now = seen.tool[2] >= TOP_MM if self.up else not seen.holding and (seen.opening or 0) > OPEN_ABOVE
        self.finished = self.finished + 1 if now else 0
        if self.finished < 2 and t - self.sent < FOLLOW_S - 1e-6:
            return None
        if not self.up:
            self.sent, self.up, self.finished = t, True, 0
            return "move up"
        if empties >= 2:  # still closed: a pick up or put now is on commands.json's do_not_send
            self.sent, self.up, self.finished = t, False, 0
            return self.FIRST
        return None if seen.holding else ""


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
            text = self.recovery.step(t, seen, self.empties)
            if text == "":
                self.recovery = None
                return self.pick.text
            return text

    def score(self, row: dict, seen: Seen) -> None:
        row["success"] = self.ended == "success"


class Long(Trial):
    def __init__(self, seed: int, condition: str, home: b.Point) -> None:
        super().__init__()
        blocks, self.clauses = long_case(seed)
        self.start = steer.State(home, b.HOME_YAW_DEG, b.OPEN, None, blocks)
        self.condition = condition
        self.index = 0  # of the clause being asked
        self.over_readings = 0
        self.recovery: Recovery | None = None
        self.recoveries = 0

    def begin(self, seen: Seen) -> str:
        if self.condition == "full":
            return long_instruction(self.clauses)
        return self._ask(0, seen)

    def _ask(self, first: int, seen: Seen) -> str | None:
        """The put of the first clause from `first` that can still be asked: its bin doesn't hold the colour and
        a block of it is on the table. Ends the run if there is none."""
        for i in range(first, len(self.clauses)):
            colour, bin_name = self.clauses[i]
            where = {n: steer.where(p) for n, p in seen.positions.items() if steer.colour_of(n) == colour}
            if bin_name not in where.values() and "table" in where.values():
                self.index, self.over_readings, self.was = i, 0, where
                text = put_text(colour, bin_name)
                on_table = {n: (*_mm(p)[:2], 0.0) for n, p in seen.positions.items() if steer.where(p) != "lost"}
                before = steer.State(seen.tool, 0.0, b.OPEN, None, on_table)
                self.command = steer.Command(text, "goal", "put", None), before
                return text
        self.ended = "complete"
        return None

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
            text = self.recovery.step(t, seen, self.empties)
            if text != "":
                return text
            self.recovery = None
            return self._ask(self.index + self._spoiled(seen), seen)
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
            return self._ask(self.index + 1, seen)

    def score(self, row: dict, seen: Seen) -> None:
        filled = placed(seen.positions, seen.holding, seen.tool)
        held = [n for n, p in seen.positions.items()
                if seen.holding and math.dist(_mm(p), seen.tool) < steer_expert.HELD_MM]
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
        seen = await observe()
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
                    seen = await observe()
            trial.score(row, seen)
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
