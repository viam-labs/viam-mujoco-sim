"""examples/language-blocks/steer.py: the two-bin, six-block scene."""

import asyncio
import hashlib
import importlib.util
import itertools
import json
import math
import random
import re
import signal
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest import example_path
from test_language_blocks import Cell, deliver, episode_row, lines, run_main, signals, train_labels, write_rows  # noqa: F401
from test_parcel_sort import MODELS, component

from mujoco_module.models import obstacle as obstacle_module
from mujoco_module.models.camera import MujocoCamera

CELL_MODELS = {**MODELS, "viam-labs:mujoco-sim:camera": MujocoCamera}
HERE = example_path("steerable-blocks.json").parent


def load(name="steer"):
    sys.path.insert(0, str(HERE))  # steer.py imports blocks, as a script run from its folder does
    try:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(HERE))
    return module


steer = load()
b = steer.b
steer_expert, steer_labels, wordings = load("steer_expert"), load("steer_labels"), load("wordings")


def config(name="steerable-blocks.json"):
    return {item["name"]: item for item in json.loads(example_path(name).read_text())["components"]}


# -- names and layouts ----------------------------------------------------------------


def test_names_and_bins():
    assert steer.NAMES == ("red-block", "red-block-2", "green-block", "green-block-2", "blue-block", "blue-block-2")
    assert [steer.colour_of(n) for n in steer.NAMES] == ["red", "red", "green", "green", "blue", "blue"]
    assert steer.BINS == {"grey": b.BIN_MM, "yellow": steer.BINS["yellow"]}
    assert (steer.WORK_X_MM, steer.WORK_Y_MM, steer.WORK_Z_MM) == ((340, 660), (-260, 100), (100, 330))


def test_six_block_layouts_are_apart_in_the_start_area_and_quick():
    start = time.perf_counter()
    layouts = [steer.layout(seed) for seed in range(2000)]
    assert time.perf_counter() - start < 10
    for layout in layouts:
        assert set(layout) == set(steer.NAMES)
        for x, y, yaw in layout.values():
            assert b.AREA_X_MM[0] <= x <= b.AREA_X_MM[1] and b.AREA_Y_MM[0] <= y <= b.AREA_Y_MM[1]
            assert -b.MAX_YAW_DEG <= yaw <= b.MAX_YAW_DEG
        points = [(x, y) for x, y, _ in layout.values()]
        assert min(math.dist(p, q) for p, q in itertools.combinations(points, 2)) >= 105
    assert all(steer.layout(s) == layouts[s] for s in range(50))
    assert len({tuple(layout.values()) for layout in layouts}) == 2000


def test_no_layout_has_more_than_six_blocks():
    with pytest.raises(ValueError):
        steer.layout(0, n=7)


def test_three_block_layouts_have_one_of_each_colour():
    for seed in range(200):
        layout = steer.layout(seed, n=3)
        assert layout == steer.layout(seed, n=3)
        assert sorted(steer.colour_of(n) for n in layout) == ["blue", "green", "red"]
        points = [(x, y) for x, y, _ in layout.values()]
        assert min(math.dist(p, q) for p, q in itertools.combinations(points, 2)) >= 105


def test_the_old_layouts_have_not_changed():
    text = repr([b.layout(seed) for seed in range(100)])
    assert hashlib.sha256(text.encode()).hexdigest() == "145e9339ecea2f04a882e8bac5198e9e2bd6222c76066dec4c78c05f6e9829e3"


# -- where a block is, and where it shows -----------------------------------------------


def test_where():
    for name, (x, y) in steer.BINS.items():
        assert steer.where((x / 1000, y / 1000, 0.03)) == name
    assert steer.where((0.5, -0.07, 0.03)) == "table"
    assert steer.where((0.5, -0.07, 0.3)) == "table"  # held over it
    x, y = steer.BINS["yellow"]
    assert steer.where((x / 1000, y / 1000, 0.2)) == "table"  # held over a bin is not in it
    assert steer.where((0.5, -0.07, -0.05)) == "lost"
    assert steer.where((0.9, -0.07, 0.025)) == "lost"  # on the floor past the table


def test_parked_places_are_lost_and_out_of_the_picture():
    assert set(steer.PARKED) == set(steer.NAMES)
    for x, y, z in steer.PARKED.values():
        assert steer.pixel((x, y, z)) is None
        assert steer.where((x / 1000, y / 1000, z / 1000)) == "lost"
    for p, q in itertools.combinations(steer.PARKED.values(), 2):
        assert math.dist(p, q) >= b.MIN_GAP_MM


def test_pixel_is_none_behind_the_camera_and_past_the_picture():
    camera = config()["scene-cam"]
    position = np.array([camera["frame"]["translation"][k] for k in "xyz"])
    target = np.array(camera["attributes"]["target"]) * 1000
    assert steer.pixel(tuple(2 * position - target)) is None
    assert steer.pixel((500, 2000, 30)) is None
    assert steer.pixel(tuple(target)) == (128, 128)


@pytest.fixture
def scene(running_sim, u_pieces, monkeypatch):
    """The steerable scene, paused, as {component name: model}."""
    scaled = [(np.asarray(v) * [1.5, 1.5, 1], f) for v, f in u_pieces]
    monkeypatch.setattr(obstacle_module, "load_pieces", lambda label, mesh: scaled)
    made = {}
    for name, item in config().items():
        if item["model"] in CELL_MODELS:
            if item["model"] == "viam-labs:mujoco-sim:world":
                item["attributes"]["real_time"] = False
            made[name] = CELL_MODELS[item["model"]].new(component(item), {})
    running_sim.pause()
    return made


def put(sim, name, place_mm):
    sim.set_prop_pose(name, [v / 1000 for v in place_mm], [1, 0, 0, 0])


def pictures(made):
    return [made[cam]._h().get_rgb().astype(int) for cam in ("scene-cam", "wrist-cam")]


def test_parked_blocks_are_in_neither_camera(scene, running_sim):
    for name, place in steer.PARKED.items():
        put(running_sim, name, place)
    parked = pictures(scene)
    for i, name in enumerate(steer.NAMES):
        put(running_sim, name, (100_000 + 1000 * i, 0, 25))  # as good as gone
    for seen, empty in zip(parked, pictures(scene)):
        assert np.array_equal(seen, empty)
    put(running_sim, "red-block", (500, -70, b.PLACE_Z_MM))  # the comparison can tell
    assert not np.array_equal(pictures(scene)[0], parked[0])


def test_pixel_is_where_the_block_shows(scene, running_sim):
    for name, place in steer.PARKED.items():
        put(running_sim, name, place)
    places = {"red-block": (380, -220), "green-block": (620, 80), "blue-block": (620, -220),
              "red-block-2": (380, 80)}
    for name, (x, y) in places.items():
        put(running_sim, name, (x, y, b.PLACE_Z_MM))
        img = scene["scene-cam"]._h().get_rgb().astype(int)
        channel = ("red", "green", "blue").index(steer.colour_of(name))
        mine = img[..., channel]
        others = np.delete(img, channel, axis=2).max(axis=2)
        v, u = np.nonzero((mine > 50) & (2 * others < mine))
        assert len(u) > 100, name
        seen = ((u.min() + u.max() + 1) / 2 * 256 / 640, (v.min() + v.max() + 1) / 2 * 256 / 480)
        assert steer.pixel((x, y, b.PLACE_Z_MM)) == pytest.approx(seen, abs=2), name
        put(running_sim, name, steer.PARKED[name])


# -- the scene ------------------------------------------------------------------------


def test_the_config_keeps_what_the_old_demos_saw():
    new, old = config(), config("language-blocks.json")
    for name in ("scene-cam", "pick-arm", "pick-gripper", "wrist-cam"):
        assert new[name] == old[name]


def test_the_config_holds_two_bins_and_six_blocks():
    cfg = json.loads(example_path("steerable-blocks.json").read_text())
    for item in cfg["components"]:
        if item["model"] in CELL_MODELS:
            CELL_MODELS[item["model"]].validate_config(component(item))
    items = config()
    props = items["sim-world"]["attributes"]["props"]
    assert [p["name"] for p in props] == list(steer.NAMES)
    for p in props:  # the two of a colour look alike
        assert p["color"] == props[steer.NAMES.index(f"{steer.colour_of(p['name'])}-block")]["color"]
        x, y = (v * 1000 for v in p["position"][:2])
        outside = math.hypot(max(b.AREA_X_MM[0] - x, 0, x - b.AREA_X_MM[1]),
                             max(b.AREA_Y_MM[0] - y, 0, y - b.AREA_Y_MM[1]))
        assert outside >= 90  # spawned clear of every layout
    table = items["table"]["frame"]
    for bin_name, component_name in (("grey", "bin"), ("yellow", "yellow-bin")):
        frame = items[component_name]["frame"]["translation"]
        assert (frame["x"], frame["y"]) == steer.BINS[bin_name]
        assert items[component_name]["attributes"]["scale"] == items["bin"]["attributes"]["scale"]
        for axis, at in zip("xy", steer.BINS[bin_name]):  # on the table
            assert abs(at - table["translation"][axis]) + b.BIN_HALF_MM <= table["geometry"][axis] / 2
        for dx, dy, z in itertools.product((-1, 1), (-1, 1), (b.TABLE_TOP_MM, b.BIN_RIM_MM)):
            corner = (frame["x"] + dx * b.BIN_HALF_MM, frame["y"] + dy * b.BIN_HALF_MM, z)
            assert steer.pixel(corner) is not None


# -- commands and demo plans ------------------------------------------------------------

HOME = (-134.0, 492.0, 332.0)  # about the UR5e's tool point at its own home
SEEDS = {"sort": range(20000, 20120), "branch": range(21000, 21160),
         "switch": range(22000, 22060), "recover": range(23000, 23060)}
COMMANDS = json.loads((HERE / "commands.json").read_text())
KINDS = {c["text"]: c["kind"] for c in COMMANDS["commands"]}
POINT = re.compile(r" at \[(\d+), (\d+)\]")
CLAUSE = re.compile(r"put the (red|green|blue) block in the (grey|yellow) bin")


def plain(text):
    """A span's text as commands.json has it."""
    text = POINT.sub("", text)
    text = re.sub(r"\b(red|green|blue)\b", "<colour>", text)
    return re.sub(r"\b(grey|yellow)\b", "<bin>", text)


def bin_at(x, y):
    return next((n for n, (bx, by) in steer.BINS.items() if max(abs(x - bx), abs(y - by)) < b.BIN_HALF_MM), None)


def positions(blocks, held, at):
    """Every prop's centre in metres, as the simulator would give it."""
    out = {n: [v / 1000 for v in p] for n, p in steer.PARKED.items()}
    for name, (x, y, _) in blocks.items():
        out[name] = [x / 1000, y / 1000, b.PLACE_Z_MM / 1000]
    if held:
        out[held] = [at[0] / 1000, at[1] / 1000, (at[2] - b.GRASP_Z_MM + b.PLACE_Z_MM) / 1000]
    return out


class Replay:
    """A plan's track played on its start state, from the tool's path and the jaws alone: what is grasped and
    released, and where. frames: one (t, tool, yaw, grip, held, blocks) each 0.1 s."""

    def __init__(self, plan):
        start = plan.start
        blocks, held, grip = dict(start.blocks), start.held, start.grip
        self.frames, self.moved = [], {held} - {None}
        for tick in range(round(plan.track.t * 10) + 1):
            at, yaw, wanted = plan.track.sample(tick / 10)
            if wanted != grip and wanted == b.CLOSED and at[2] <= b.GRASP_Z_MM + 5:
                near = [n for n, (x, y, turn) in blocks.items()
                        if math.dist((x, y), at[:2]) < 10 and abs((turn - yaw + 45) % 90 - 45) < 10]
                if near:
                    held = near[0]
                    self.moved.add(held)
            elif wanted != grip and wanted == b.OPEN and held:
                if not bin_at(*at[:2]):
                    assert at[2] <= b.GRASP_Z_MM + 5, "let go of a block in mid-air"
                blocks[held] = (at[0], at[1], yaw)
                others = [p for n, p in blocks.items() if n != held]
                assert all(math.dist(at[:2], p[:2]) >= 60 for p in others), "placed on another block"
                held = None
            grip = wanted
            self.frames.append((tick / 10, at, yaw, grip, held, dict(blocks)))

        self.start = (0.0, start.at, start.yaw, start.grip, start.held, start.blocks)

    def at(self, t):
        return self.frames[round(t * 10)]

    def before(self, t):
        """The frame a command starting at t is given in: the tool's place, and the jaws and blocks before
        any change it makes at once."""
        i = round(t * 10)
        return (*self.frames[i][:3], *(self.frames[i - 1] if i else self.start)[3:])


@pytest.fixture(scope="module")
def plans():
    return {(kind, seed): steer.episode_plan(kind, seed, HOME) for kind, seeds in SEEDS.items() for seed in seeds}


@pytest.fixture(scope="module")
def replays(plans):
    return {key: Replay(plan) for key, plan in plans.items()}


def every(plans, replays):
    for key, plan in plans.items():
        for span in plan.spans:
            yield key, plan, replays[key], span


def test_kind_of():
    for kind, seeds in SEEDS.items():
        assert {steer.kind_of(s) for s in seeds} == {kind}
    for kind, first, last in (("sort", 24000, 24004), ("branch", 24010, 24015),
                              ("switch", 24020, 24024), ("recover", 24030, 24033)):
        assert {steer.kind_of(s) for s in range(first, last + 1)} == {kind}
    for seed in (19999, 20120, 24005, 30000):
        with pytest.raises(ValueError):
            steer.kind_of(seed)


def test_every_span_is_a_listed_command_with_enough_frames(plans, replays):
    assert set(COMMANDS) == {"notes", "commands"}
    for entry in COMMANDS["commands"]:
        assert set(entry) == {"text", "kind", "ends"} and entry["kind"] in ("goal", "keep_going")
    assert len(KINDS) == len(COMMANDS["commands"])
    frames = dict.fromkeys(KINDS, 0.0)
    for (kind, _), plan, _, span in every(plans, replays):
        assert span.kind == "subtask" and plain(span.text) in KINDS, span.text
        frames[plain(span.text)] += (span.end_s - span.start_s) * 10 * (0.5 if kind == "sort" else 1.0)
    assert min(frames.values()) >= 750, frames
    for plan in plans.values():
        assert plan.commands == [s.text for s in plan.spans]


def test_spans_cover_the_track_and_hold_or_keep_going(plans, replays):
    for (kind, seed), plan, replay, span in every(plans, replays):
        tool = [replay.frames[i][1] for i in range(round(span.start_s * 10), round(span.end_s * 10) + 1)]
        steps = [math.dist(p, q) for p, q in itertools.pairwise(tool)]
        if KINDS[plain(span.text)] == "goal":
            # a sort sentence goes straight on from one clause to the next
            if not span.interrupted and not (kind == "sort" and span is not plan.spans[-1]):
                assert len(steps) >= 20 and max(steps[-20:]) == 0, (seed, span.text)
            continue
        assert not span.interrupted and span.end_s - span.start_s >= 3.0 - 1e-9
        axis, sign = {"move left": (1, 1), "move right": (1, -1), "move forward": (0, 1), "move back": (0, -1),
                      "move up": (2, 1), "move down": (2, -1)}[span.text]
        edge = (steer.WORK_X_MM, steer.WORK_Y_MM, steer.WORK_Z_MM)[axis][sign > 0]
        moving = [s for s in steps if s > 0]
        assert moving and steps[:len(moving)] == moving, "it starts at once and stops only at the end"
        assert all(50 <= s * 10 <= 60.001 for s in moving), (seed, span.text, moving[0] * 10)
        for i in range(3):
            assert tool[-1][i] - tool[0][i] == pytest.approx(sign * sum(moving) if i == axis else 0, abs=1e-6)
        if len(moving) < len(steps):
            assert tool[-1][axis] == pytest.approx(edge)
        assert sign * (edge - tool[-1][axis]) >= -1e-6
    for plan in plans.values():
        assert plan.spans[0].start_s == 0 and plan.spans[-1].end_s == plan.track.t
        assert all(a.end_s == z.start_s for a, z in zip(plan.spans, plan.spans[1:]))


def test_only_switch_plans_cut_a_command_short(plans):
    for (kind, seed), plan in plans.items():
        assert sum(s.interrupted for s in plan.spans) == (kind == "switch"), seed


def test_branch_pairs_share_a_start_and_differ_at_once(plans):
    for seed in range(21000, 21160, 2):
        one, two = plans["branch", seed], plans["branch", seed + 1]
        assert one.start == two.start == steer.start_state(seed // 2)
        assert POINT.sub("", one.commands[0]) != POINT.sub("", two.commands[0])
        for plan in (one, two):
            assert 3 <= len(plan.commands) <= 6


def test_start_states_differ_and_are_safe():
    states = [steer.start_state(seed) for seed in range(30000, 30048)]
    assert len({repr(s) for s in states}) == 48
    assert states == [steer.start_state(seed) for seed in range(30000, 30048)]
    states += [steer.start_state(seed) for seed in range(500)]
    for s in states:
        assert 1 <= len(s.blocks) <= 6 and set(s.blocks) <= set(steer.NAMES)
        for axis, limits in zip(s.at, (steer.WORK_X_MM, steer.WORK_Y_MM, steer.WORK_Z_MM)):
            assert limits[0] <= axis <= limits[1] or bin_at(*s.at[:2]) or s.at[2] == b.GRASP_Z_MM
        assert s.held is None or (s.grip == b.CLOSED and s.held in s.blocks)
        binned = [(bin_at(x, y), steer.colour_of(n)) for n, (x, y, _) in s.blocks.items()
                  if n != s.held and bin_at(x, y)]
        assert len(binned) == len(set(binned))
        verbs = {c.verb for c in steer.allowed(s)}
        assert verbs & {"pick up", "put", "move above"} and verbs & {"move over", "open", "close"}
        assert verbs & {f"move {d}" for d in ("left", "right", "forward", "back", "up", "down")}
    for held, grip in ((False, b.OPEN), (False, b.CLOSED), (True, b.CLOSED)):
        assert sum((s.held is not None) == held and s.grip == grip for s in states) > 30
    assert sum(s.at[2] < 170 for s in states) > 50 and sum(s.at[2] > 250 for s in states) > 50


def test_no_command_names_a_bin_holding_its_colour_and_three_blocks_move_at_most(plans, replays):
    for (kind, seed), plan, replay, span in every(plans, replays):
        _, _, _, _, held, blocks = replay.before(span.start_s)
        named = next((n for n in steer.BINS if f"{n} bin" in span.text), None)
        if named:
            colour = next((c for c in b.COLOURS if f"{c} block" in span.text), None)
            colour = colour or (held and steer.colour_of(held))
            if colour:
                assert (named, colour) not in {(bin_at(x, y), steer.colour_of(n))
                                               for n, (x, y, _) in blocks.items() if n != held}, (seed, span.text)
    for replay in replays.values():
        assert len(replay.moved) <= 3


def test_no_pick_or_put_with_the_jaws_closed_on_nothing_and_no_dropping(plans, replays):
    for (kind, seed), plan, replay, span in every(plans, replays):
        _, at, _, grip, held, _ = replay.before(span.start_s)
        if grip == b.CLOSED and held is None:
            assert not span.text.startswith(("pick up", "put")), (seed, span.text)
        if span.text == "open the gripper" and held:
            assert bin_at(*at[:2]) or at[2] <= b.GRASP_Z_MM + 5


def test_recover_plans(plans, replays):
    for seed in SEEDS["recover"]:
        plan = plans["recover", seed]
        start = plan.start
        assert start.grip == b.CLOSED and start.held is None and start.at[2] == b.GRASP_Z_MM
        assert plan.commands[:2] == ["open the gripper", "move up"] and len(plan.commands) == 3
        colour = re.match(r"pick up the (red|green|blue) block", plan.commands[2]).group(1)
        near = {n: math.dist(p[:2], start.at[:2]) for n, p in start.blocks.items()}
        target = min(near, key=near.get)
        assert steer.colour_of(target) == colour and 58 <= near[target] <= 75
        assert all(d >= b.MIN_GAP_MM for n, d in near.items() if n != target)
        assert replays["recover", seed].moved == {target}


def test_switch_plans(plans, replays):
    styles = set()
    for seed in SEEDS["switch"]:
        plan, replay = plans["switch", seed], replays["switch", seed]
        first, second = plan.spans
        assert first.interrupted and not second.interrupted
        assert POINT.sub("", first.text) != POINT.sub("", second.text)
        before, after = replay.before(first.start_s), replay.at(first.end_s)
        assert before[4] == after[4], "cut before the target is lifted, or while it is still carried"
        assert before[5] == after[5]
        if before[4]:  # carrying: change bins
            assert first.text.startswith("move over the") and not bin_at(*after[1][:2])
            styles.add("carry")
        else:
            assert first.text.startswith(("pick up", "put"))
            assert all(f[3] == b.OPEN for f in replay.frames[:round(first.end_s * 10) + 1])
            colours = [re.search(r"(red|green|blue) block", s.text).group(1) for s in (first, second)]
            styles.add("block" if colours[0] != colours[1] else "bin")
    assert styles == {"carry", "block", "bin"}


def test_sort_plans(plans, replays):
    clauses, started_binned = set(), 0
    for (kind, seed), plan in plans.items():
        if kind != "sort":
            assert plan.task is None
            continue
        parts = plan.task.split(", then ")
        assert 1 <= len(parts) <= 3 and all(CLAUSE.fullmatch(p) for p in parts), plan.task
        clauses.add(len(parts))
        assert [POINT.sub("", t) for t in plan.commands] == parts
        started_binned += any(bin_at(x, y) for x, y, _ in plan.start.blocks.values())
        final = replays["sort", seed].frames[-1][5]
        for colour, name in (CLAUSE.fullmatch(p).groups() for p in parts):
            assert any(steer.colour_of(n) == colour and bin_at(x, y) == name for n, (x, y, _) in final.items())
    assert clauses == {1, 2, 3} and started_binned > 20
    assert any(plans["sort", s].start.at == HOME for s in SEEDS["sort"])
    assert {len(plans["sort", s].start.blocks) for s in SEEDS["sort"]} == set(range(1, 7))


def test_done_is_true_at_the_end_of_each_command_and_false_when_cut_short(plans, replays):
    for (kind, seed), plan, replay, span in every(plans, replays):
        _, at, _, grip, held, blocks = replay.before(span.end_s)
        got = steer.done(span.command, span.before, positions(blocks, held, at), held is not None, grip, at)
        assert got is (not span.interrupted), (seed, span.text)
        assert span.command.text == span.text and span.before.at == replay.at(span.start_s)[1]


def test_done_is_false_before_a_goal_command_starts(plans, replays):
    for (kind, seed), plan, replay, span in every(plans, replays):
        _, at, _, grip, held, blocks = replay.before(span.start_s)
        if span.text.startswith(("move left", "move right", "move forward", "move back", "move up",
                                 "move down", "hold")) or (grip == b.CLOSED and span.text.startswith("close")):
            continue
        if span.text.startswith("pick up") and held:
            continue
        assert not steer.done(span.command, span.before, positions(blocks, held, at), held is not None, grip,
                              at), (seed, span.text)


def test_commands_are_pointed_about_a_third_of_the_time(plans, replays):
    pointed = total = 0
    for _, _, replay, span in every(plans, replays):
        if "<" not in plain(span.text):
            assert not POINT.search(span.text)
            continue
        total += 1
        found = POINT.search(span.text)
        if found:
            pointed += 1
            assert all(0 <= int(v) <= 255 for v in found.groups())
            _, at, _, _, held, blocks = replay.before(span.start_s)
            if span.command.verb == "move over":
                x, y = steer.BINS[span.command.target]
                point = (x, y, (b.TABLE_TOP_MM + b.BIN_RIM_MM) / 2)
            else:
                point = [v * 1000 for v in positions(blocks, held, at)[span.command.target]]
            assert tuple(map(int, found.groups())) == steer.pixel(point), span.text
    assert 0.25 <= pointed / total <= 0.40, pointed / total


def test_a_point_off_the_picture_falls_back_to_the_plain_form():
    state = steer.State((500.0, -70.0, 200.0), 0.0, b.OPEN, None, {"red-block": (2000.0, 0.0, 0.0)})
    command = steer.Command("pick up the red block", "goal", "pick up", "red-block")
    assert steer.pointed(command, state) == "pick up the red block"
    seen = steer.State(state.at, 0.0, b.OPEN, None, {"red-block": (500.0, -70.0, 0.0)})
    u, v = steer.pixel((500, -70, b.PLACE_Z_MM))
    assert steer.pointed(command, seen) == f"pick up the red block at [{u}, {v}]"
    put = steer.Command("put the red block in the grey bin", "goal", "put", "red-block")
    assert steer.pointed(put, seen) == f"put the red block at [{u}, {v}] in the grey bin"


def test_the_nearest_block_of_a_colour_for_a_plain_command():
    blocks = {"red-block": (400.0, -200.0, 0.0), "red-block-2": (600.0, 50.0, 0.0)}
    state = steer.State((590.0, 40.0, 250.0), 0.0, b.OPEN, None, blocks)
    track, spans = b.Track([(0.0, state.at, state.yaw, state.grip)]), []
    command = steer.Command("pick up the red block", "goal", "pick up", "red-block")
    after = steer.perform(track, spans, state, command, random.Random(0))
    assert after.held == "red-block-2" and spans[0].command.target == "red-block-2"


def test_a_held_block_clears_the_blocks_and_rims_on_every_sideways_move(plans, replays):
    half = b.BLOCK_MM / 2
    for (kind, seed), replay in replays.items():
        for before, now in zip(replay.frames, replay.frames[1:]):
            at, held, blocks = now[1], now[4], now[5]
            if math.dist(before[1][:2], at[:2]) < 1e-6:
                continue
            for point in (before[1], at):
                if held is None:
                    assert point[2] >= b.LOW_MM - 1e-6, (seed, now[0])
                    continue
                bottom = point[2] - b.GRASP_Z_MM + b.PLACE_Z_MM - half
                for name, (x, y, _) in blocks.items():
                    if name != held and math.dist((x, y), point[:2]) < 2 * half * math.sqrt(2) + 10:
                        assert bottom >= b.TABLE_TOP_MM + b.BLOCK_MM + 10, (seed, now[0])
                for x, y in steer.BINS.values():
                    if max(abs(point[0] - x), abs(point[1] - y)) < b.BIN_HALF_MM + half * math.sqrt(2) + 10:
                        assert bottom >= b.BIN_RIM_MM + 10 - 1e-6, (seed, now[0], point)


def test_plans_are_the_same_every_time(plans):
    for key in [("sort", 20000), ("branch", 21001), ("switch", 22002), ("recover", 23003)]:
        assert steer.episode_plan(*key, HOME) == plans[key]


def test_a_sort_plan_stands_still_only_for_the_jaws_and_at_the_end(plans, replays):
    """Half the sort frames are trained on the whole sentence, where a pause between clauses would teach the
    arm to stop."""
    for seed in SEEDS["sort"]:
        frames = replays["sort", seed].frames
        still = 0
        for before, now in itertools.pairwise(frames[:-20]):  # the last 2 s are the last clause's hold
            still = still + 1 if before[1] == now[1] and before[3] == now[3] else 0
            assert still <= 10, (seed, now[0])
        assert len({f[1] for f in frames[-21:]}) == 1


def test_a_pick_never_rises_from_over_its_block(plans, replays):
    started_over = 0
    for (kind, seed), _, replay, span in every(plans, replays):
        if span.command.verb not in ("pick up", "put") or span.before.held:
            continue
        x, y, yaw = span.before.blocks[span.command.target]
        over, height, start = False, 0.0, span.before.at
        for i in range(round(span.start_s * 10), round(span.end_s * 10) + 1):
            _, at, turned, _, held, _ = replay.frames[i]
            if held:
                break
            here = math.dist(at[:2], (x, y))
            if math.dist(start[:2], (x, y)) < 60 and start[2] >= b.LOW_MM - 1e-6:  # around it, not low
                assert at[2] <= max(start[2], b.LOW_MM) + 1e-6, (seed, span.text, start, at)
            if over:
                assert at[2] <= height + 1e-6, (seed, span.text, at)
            if here < 1 and abs(turned - yaw) < 5:
                started_over += i == round(span.start_s * 10)
                over, height = True, at[2]
    assert started_over >= 10


def clear_of_bins(at, yaw):
    """Whether the open or closed gripper there is 10 mm or more from both bins' walls: 114 mm out from a bin's
    centre; the jaws reach 76 mm along their line, 38 mm across it and 18 mm below the tool point."""
    if at[2] - 18 >= b.BIN_RIM_MM + 10:
        return True
    h = math.radians(yaw)
    reach = (76 * abs(math.cos(h)) + 38 * abs(math.sin(h)), 76 * abs(math.sin(h)) + 38 * abs(math.cos(h)))
    return all(any(abs(at[i] - centre[i]) >= 114 + reach[i] + 10 for i in (0, 1)) for centre in steer.BINS.values())


def in_work_area(at):
    return steer.WORK_X_MM[0] <= at[0] <= steer.WORK_X_MM[1] and steer.WORK_Y_MM[0] <= at[1] <= steer.WORK_Y_MM[1]


def test_every_start_is_clear_of_the_bins_and_recovery_starts_inside_the_work_area(plans):
    states = [p.start for p in plans.values()] + [steer.start_state(s) for s in range(30000, 30500)]
    states += [steer.episode_plan("recover", s, HOME).start for s in range(31000, 31048)]
    for state in states:
        assert clear_of_bins(state.at, state.yaw), state
    for seed in (*SEEDS["recover"], *range(31000, 31048)):
        state = steer.episode_plan("recover", seed, HOME).start
        assert in_work_area(state.at), seed
        for name, (x, y, turn) in state.blocks.items():
            # beside its block: 10 mm between the jaws, 20 mm from their middle there, and the block
            h = math.radians(state.yaw)
            across = abs(-(x - state.at[0]) * math.sin(h) + (y - state.at[1]) * math.cos(h))
            if math.dist((x, y), state.at[:2]) < b.MIN_GAP_MM:
                assert across >= 20 + 27 + 10, (seed, name, across)


def start_class(state):
    jaws = "holding" if state.held else "open" if state.grip == b.OPEN else "empty"
    return jaws, "table" if state.at[2] <= 40 else "low" if state.at[2] < 170 else "high"


def test_no_start_class_gives_the_command_away(plans):
    verbs = {}
    for plan in plans.values():
        for span in plan.spans:
            verbs.setdefault(start_class(span.before), set()).add(span.command.verb)
    assert ("empty", "table") in verbs
    for found, seen in verbs.items():
        assert len(seen) >= 3, (found, seen)


def test_many_branches_start_closed_on_nothing_at_table_height(plans):
    low = [p for (kind, _), p in plans.items() if kind == "branch" and start_class(p.start) == ("empty", "table")]
    assert len(low) >= 20
    assert all(p.start.at[2] == b.GRASP_Z_MM and in_work_area(p.start.at) for p in low)
    assert len({p.spans[0].command.verb for p in low}) >= 4
    assert sum(p.spans[0].command.verb == "open" for p in low) <= len(low) / 2


def test_points_often_pick_the_farther_of_two(plans, replays):
    far = near = 0
    for (kind, seed), plan, _, span in every(plans, replays):
        block_switch = kind == "switch" and seed % 3 == 0
        if not (kind == "branch" or block_switch) or not POINT.search(span.text):
            continue
        if span.command.verb not in ("pick up", "put", "move above") or span.command.target == span.before.held:
            continue
        colour = steer.colour_of(span.command.target)
        out = [n for n, p in span.before.blocks.items()
               if steer.colour_of(n) == colour and n != span.before.held and not bin_at(*p[:2])]
        if len(out) < 2:
            continue
        nearest = min(out, key=lambda n: math.dist(span.before.blocks[n][:2], span.before.at[:2]))
        far, near = far + (span.command.target != nearest), near + (span.command.target == nearest)
    assert far >= 10 and far >= near, (far, near)


def test_one_state_and_one_instruction_call_for_one_motion(plans, replays):
    """Two frames with the same instruction, the tool within 10 mm and 8 degrees, the same jaws and held colour,
    and what the instruction is about within 20 mm, move alike over the next 2 s (or what is left of both). A
    command is about its block; a sort frame counts a second time with the whole sentence, which runs on past
    the command's end and is about every block there is. Differences that are allowed, being no different in
    what is asked:
    - a wait for the jaws: standing still within 1 s of their opening or closing;
    - heights above 100 mm, which are drawn at random;
    - up to 150 mm sideways over the 2 s: carries come from different places, by random midpoints. Never, though,
      one frame standing still for all of the next 2 s while the other goes more than 20 mm sideways."""
    frames = {}  # (instruction, jaws, held colour, cell of the tool) -> [(yaw, tool, about, later positions)]
    for key, plan in plans.items():
        replay = replays[key]
        changes = [f[0] for e, f in zip(replay.frames, replay.frames[1:]) if e[3] != f[3]]
        changes += [0.0] if replay.frames[0][3] != plan.start.grip else []
        path = [(*f[1][:2], min(f[1][2], 100.0)) for f in replay.frames]
        for span in plan.spans:
            for i in range(round(span.start_s * 10), round(span.end_s * 10)):
                t, at, yaw, grip, held, blocks = replay.frames[i]
                if at == replay.frames[i + 1][1] and any(abs(t - c) <= 1.0 + 1e-9 for c in changes):
                    continue
                places = {n: at[:2] if n == held else p[:2] for n, p in blocks.items()}
                about_block = span.command.verb in ("pick up", "put", "move above")
                said = [(POINT.sub("", span.text), round(span.end_s * 10),
                         [places[span.command.target]] if about_block else [])]
                if plan.task:
                    said.append((plan.task, len(path) - 1, sorted(places.values())))
                for text, end, about in said:
                    cell = (text, grip, held and steer.colour_of(held), *(int(v // 10) for v in at))
                    until = min(end, i + 20) + 1
                    stands = until - i == 21 and all(f[1] == at for f in replay.frames[i:until])
                    frames.setdefault(cell, []).append((yaw, at, about, path[i:until], stands))
    compared = 0
    for (text, grip, held, *cell), mine in frames.items():
        near = [f for d in itertools.product((-1, 0, 1), repeat=3)
                for f in frames.get((text, grip, held, *(c + v for c, v in zip(cell, d))), [])]
        for yaw, at, about, path, stands in mine:
            for yaw2, at2, about2, path2, _ in near:
                if (abs(yaw - yaw2) > 8 or math.dist(at, at2) > 10 or len(about) != len(about2)
                        or any(math.dist(p, q) > 20 for p, q in zip(about, about2))):
                    continue
                n = min(len(path), len(path2)) - 1
                one = [path[n][j] - path[0][j] for j in range(3)]
                two = [path2[n][j] - path2[0][j] for j in range(3)]
                compared += 1
                assert math.dist(one[:2], two[:2]) <= 150 and abs(one[2] - two[2]) <= 50, (text, at, one, two)
                assert not (stands and n == 20 and math.hypot(*two[:2]) > 20), ("stands or goes", text, at, two)
    assert compared > 10_000


# -- steer_expert.py, against the fake cell ---------------------------------------------


class SixCell(Cell):
    """test_language_blocks' Cell with the steerable scene's six props."""

    def __init__(self):
        super().__init__()
        self.positions = {n: [0.71, i / 10, 0.03] for i, n in enumerate(steer.NAMES)}
        self.grips = []  # ("grab" or "open", tool) as each happens
        self.slips = 0  # this many grabs at a block close on nothing
        self.stuck = set()  # props set_prop_pose doesn't move

    async def do_command(self, command, **kwargs):
        verb = command.get("command")
        if verb == "set_prop_pose":
            if command["prop"] not in self.stuck:
                x, y, z = command["position"]
                self.positions[command["prop"]] = [x, y, min(z, 0.036)]  # it falls
            self.log.append(("set_prop_pose", self.clock.time(), command))
            return {}
        if verb == "get_prop_pose":
            return {"pose": {"position": list(self.positions[command["prop"]])}}
        if verb == "reset":
            self.log.append(("reset", self.clock.time(), command))
        return await super().do_command(command, **kwargs)

    async def grab(self, **kwargs):
        self.grips.append(("grab", tuple(self.tool)))
        self.log.append(("grab", self.clock.time(), {}))
        near = any(math.dist([v * 1000 for v in p], self.tool) < 10 for p in self.positions.values())
        if near and self.slips:
            self.slips -= 1
            self.closed = True
            return True
        return await super().grab()

    async def open(self, **kwargs):
        self.grips.append(("open", tuple(self.tool)))
        self.log.append(("open", self.clock.time(), {}))
        await super().open()


def expert_args(*extra):
    return steer_expert.parse_args(["addr", "id", "sekrit", *extra])


def run_expert(cell, out, *extra):
    asyncio.run(steer_expert.run(cell, expert_args(*extra), out, cell.clock))


def moves(entries):
    return [[json.loads(c["teleop_move"])["pose"].get(k, 0.0) for k in "xyz"]
            for verb, _, c in entries if verb == "teleop_move"]


def state_of(at, grip, held, blocks, yaw=10.0):
    return steer.State(at, yaw, grip, held, blocks)


BLOCKS = {"red-block": (400.0, -200.0, 20.0), "green-block": (600.0, 50.0, -30.0),
          "blue-block": (*steer._slot(steer.State((0, 0, 0), 0, b.OPEN, None, {}), "yellow"), 5.0)}
STARTS = {
    "blocks in bins": state_of((450.0, -100.0, 250.0), b.OPEN, None, BLOCKS),
    "held": state_of((*steer.BINS["grey"], 200.0), b.CLOSED, "red-block", BLOCKS),
    "held at table height": state_of((400.0, -200.0, b.GRASP_Z_MM), b.CLOSED, "red-block", BLOCKS, yaw=20.0),
    "closed empty": state_of((500.0, -100.0, b.GRASP_Z_MM), b.CLOSED, None, BLOCKS),
    "low": state_of((600.0, 50.0, b.LOW_MM), b.OPEN, None, BLOCKS),
    "home": state_of(HOME, b.OPEN, None, BLOCKS, yaw=b.HOME_YAW_DEG),
}


@pytest.mark.parametrize("name", STARTS)
def test_set_up_puts_the_scene_in_the_start_state(name):
    state, cell = STARTS[name], SixCell()
    asyncio.run(steer_expert.set_up(cell, state, cell.clock))
    assert cell.tool == pytest.approx(list(state.at))
    assert cell.held == state.held and cell.closed == (state.grip == b.CLOSED)
    for prop in steer.NAMES:
        got = [v * 1000 for v in cell.positions[prop]]
        if prop not in state.blocks:
            assert got == pytest.approx(list(steer.PARKED[prop])), prop
        elif prop != state.held:
            assert got[:2] == pytest.approx(list(state.blocks[prop][:2])), prop
    # a block that goes in a bin is let fall in: set down at table height it would be inside the bin's floor
    placed = {c["prop"]: c["position"][2] * 1000 for v, _, c in cell.log if v == "set_prop_pose"}
    assert placed["blue-block"] >= b.PLACE_Z_MM + 40 > placed["green-block"]
    assert [v for v, _, _ in cell.log][-1] == "teleop_stop"
    # the arm comes down over the start point, and over a block it grasps, and nowhere else
    under = [state.at[:2]] + ([state.blocks[state.held][:2]] if state.held else [])
    path = moves(cell.log)
    for p, q in itertools.pairwise(path):
        if q[2] < b.APPROACH_MM[1] - 1e-6 and q[2] < p[2] - 1e-6:
            vertical = math.dist(p[:2], q[:2]) < 1e-6
            assert vertical and any(math.dist(q[:2], u) < 1e-6 for u in under), (p, q)
        if math.dist(p[:2], q[:2]) > 1e-6:
            assert min(p[2], q[2]) >= b.APPROACH_MM[1] - 1e-6, (p, q)


def test_set_up_closes_empty_jaws_clear_of_every_block():
    cell = SixCell()
    asyncio.run(steer_expert.set_up(cell, STARTS["closed empty"], cell.clock))
    ((_, tool),) = [g for g in cell.grips if g[0] == "grab"]
    assert tool[2] >= b.APPROACH_MM[1]


def test_a_failed_grasp_is_retried_once_then_fails():
    cell = SixCell()
    cell.slips = 1
    asyncio.run(steer_expert.set_up(cell, STARTS["held"], cell.clock))
    assert cell.held == "red-block" and [g[0] for g in cell.grips].count("grab") == 2
    cell = SixCell()
    cell.slips = 2
    with pytest.raises(RuntimeError, match="red-block was not grasped"):
        asyncio.run(steer_expert.set_up(cell, STARTS["held"], cell.clock))
    assert [g[0] for g in cell.grips].count("grab") == 2 and cell.log[-1][0] == "teleop_stop"


@pytest.mark.parametrize("prop", ["green-block", "green-block-2"])
def test_set_up_refuses_a_scene_that_is_not_as_asked(prop):
    cell = SixCell()
    cell.stuck = {prop}  # one that is used, one that should be out of the way
    with pytest.raises(RuntimeError, match=prop):
        asyncio.run(steer_expert.set_up(cell, STARTS["low"], cell.clock))
    assert cell.log[-1][0] == "teleop_stop"


@pytest.mark.parametrize("seed", [20000, 20001, 21000, 21001, 22000, 22001, 22002, 23000])
def test_a_demo_is_set_up_before_capture_and_tagged_and_labelled(tmp_path, seed):
    cell = SixCell()
    run_expert(cell, tmp_path, "--seeds", str(seed))
    (row,) = lines(tmp_path / "steer-episodes.jsonl")
    plan = steer.episode_plan(steer.kind_of(seed), seed, HOME)
    task = plan.task or steer.COMMAND_TASK
    assert (row["success"], row["error"], row["kind"], row["seed"], row["plan_seed"], row["task"]) == (
        True, "", steer.kind_of(seed), seed, seed, task)
    ((_, began, command),) = [c for c in cell.log if c[0] == "start_capture"]
    assert command["tags"] == [f"cmd:{task}", f"seed:{seed}", row["episode"]]
    assert command["frequency_hz"] == 10 and row["episode"].startswith("episode:")
    first = next(i for i, c in enumerate(cell.log) if c[0] == "start_capture")
    last = [i for i, c in enumerate(cell.log) if c[0] == "stop_capture"][-1]
    assert not any(c[0] in ("reset", "set_prop_pose") for c in cell.log[first:])
    assert moves(cell.log[first:last])[0] == pytest.approx(list(plan.start.at))
    # the spans follow the plan's, with no gap, from the start of capture to after it has stopped
    spans = row["spans"]
    assert [(s["kind"], s["text"]) for s in spans] == [("subtask", s.text) for s in plan.spans]
    stop = cell.log[last][1]
    assert spans[0]["start"] == began and spans[-1]["end"] == stop == row["sequence_window"][1]
    assert all(a["end"] == z["start"] for a, z in itertools.pairwise(spans))
    text = (tmp_path / "steer-episodes.jsonl").read_text()
    assert "sekrit" not in text and "addr" not in text


def test_done_is_judged_before_the_ticks_jaw_command(tmp_path):
    """A command whose end is undone by the jaws the next one moves at once."""

    def turns(seed):
        plan = steer.episode_plan("branch", seed, HOME)
        return any(a.command.verb in ("pick up", "close") and z.command.verb == "open"
                   for a, z in itertools.pairwise(plan.spans))

    seed = next(s for s in SEEDS["branch"] if turns(s))
    run_expert(SixCell(), tmp_path, "--seeds", str(seed))
    assert lines(tmp_path / "steer-episodes.jsonl")[0]["success"] is True


def test_a_command_that_is_not_done_fails_the_episode_and_names_it(tmp_path):
    seed = next(s for s in SEEDS["sort"] if steer.episode_plan("sort", s, HOME).start.held is None)
    cell = SixCell()
    cell.slips = 99  # the jaws close on nothing
    run_expert(cell, tmp_path, "--seeds", str(seed))
    (row,) = lines(tmp_path / "steer-episodes.jsonl")
    assert row["success"] is False and steer.episode_plan("sort", seed, HOME).commands[0] in row["error"]
    with pytest.raises(SystemExit, match="no successful"):
        steer_labels.package(write_rows(tmp_path / "old.jsonl", episode_row(0, "a")),
                             tmp_path / "steer-episodes.jsonl", tmp_path / "labels")


def test_an_interrupted_command_must_not_have_lifted_or_binned_its_target():
    state = state_of((500.0, -100.0, 200.0), b.OPEN, None, BLOCKS)
    command = steer.Command("pick up the red block", "goal", "pick up", "red-block")
    span = steer.Span("subtask", command.text, 0.0, 1.0, command, state, True)

    def judged(span, red, after=None):
        places = positions(BLOCKS, None, state.at) | {"red-block": [v / 1000 for v in red]}
        return steer_expert.judge(span, places, False, 100.0, state.at, after or span.before)

    assert judged(span, red=(400, -200, 30))
    assert not judged(span, red=(400, -200, b.LIFTED_MM + 5))
    assert not judged(span, red=(*steer.BINS["grey"], 30))
    carried = state_of((500.0, -100.0, 200.0), b.CLOSED, "red-block", BLOCKS)
    over = steer.Command("move over the grey bin", "goal", "move over", "grey")
    cut = steer.Span("subtask", over.text, 0.0, 1.0, over, carried, True)
    assert judged(cut, red=(500, -100, 200))  # still on its way: lifted, as it was
    assert not judged(cut, red=(*steer.BINS["grey"], 30))
    assert not judged(cut, red=(500, -100, 30))  # fallen out on the way
    # where the plan has the block picked up or put down by the cut, that is what must be seen
    put = steer.Command("put the red block in the grey bin", "goal", "put", "red-block")
    slot = (*steer._slot(state, "grey"), 30.0)
    cut = steer.Span("subtask", put.text, 0.0, 1.0, put, state, True)
    assert judged(cut, red=(500, -100, 200), after=carried)
    assert not judged(cut, red=(400, -200, 30), after=carried)
    released = state_of(state.at, b.OPEN, None, {**BLOCKS, "red-block": (*slot[:2], 0.0)})
    cut = steer.Span("subtask", put.text, 0.0, 1.0, put, carried, True)
    assert judged(cut, red=slot, after=released)
    assert not judged(cut, red=(500, -100, 30), after=released)


HELD_STARTS = [s for kind in ("branch", "switch") for s in SEEDS[kind]
               if steer.episode_plan(kind, s, HOME).start.held]


class Dropping(SixCell):
    """The held block falls out 0.5 s into the capture."""

    dropped = False

    async def do_command(self, command, **kwargs):
        began = next((t for v, t, _ in self.log if v == "start_capture"), None)
        if "teleop_move" in command and began is not None and self.held and self.clock.time() - began >= 0.5:
            self.positions[self.held] = [self.tool[0] / 1000, self.tool[1] / 1000, 0.03]
            self.held, self.dropped = None, True
        return await super().do_command(command, **kwargs)


def test_no_demo_that_loses_its_held_block_succeeds(tmp_path):
    dropped, passed = 0, []
    for seed in HELD_STARTS:
        cell = Dropping()
        run_expert(cell, tmp_path, "--seeds", str(seed))
        if cell.dropped:  # not one whose first command has let go by then
            dropped += 1
            row = lines(tmp_path / "steer-episodes.jsonl")[-1]
            passed += [(seed, row["spans"][0]["text"])] if row["success"] else []
    assert dropped > 30 and passed == []


def test_a_block_that_bounces_out_of_the_bin_it_was_opened_over_fails_the_episode(tmp_path):
    def opens_over_a_bin(seed):
        plan = steer.episode_plan(steer.kind_of(seed), seed, HOME)
        return any(s.command.verb == "open" and s.before.held and steer.bin_of(s.before.at) for s in plan.spans)

    class Bouncing(SixCell):
        async def open(self, **kwargs):
            held = self.held
            await super().open()
            if held and steer.bin_of(self.tool):
                self.positions[held] = [0.5, -0.1, 0.03]

    run_expert(Bouncing(), tmp_path, "--seeds", str(next(s for s in HELD_STARTS if opens_over_a_bin(s))))
    (row,) = lines(tmp_path / "steer-episodes.jsonl")
    assert row["success"] is False and "open the gripper" in row["error"]


def test_a_rerun_skips_the_seeds_that_succeeded(tmp_path, capsys):
    cell = SixCell()
    cell.slips = 99
    run_expert(cell, tmp_path, "--seeds", "20000")
    cell.slips = 0
    run_expert(cell, tmp_path, "--seeds", "20000-20001")
    run_expert(cell, tmp_path, "--seeds", "20000-20001")
    rows = lines(tmp_path / "steer-episodes.jsonl")
    assert [(r["seed"], r["success"]) for r in rows] == [(20000, False), (20000, True), (20001, True)]
    assert "seed 20000: already recorded" in capsys.readouterr().out


def test_a_dry_run_captures_nothing_and_keeps_to_its_own_file(tmp_path):
    cell = SixCell()
    run_expert(cell, tmp_path, "--seeds", "21000", "--dry-run")
    (row,) = lines(tmp_path / "steer-dry.jsonl")
    assert row["success"] is True and row["episode"] is None and row["sequence_window"] is None
    assert not (tmp_path / "steer-episodes.jsonl").exists()
    assert not any(c[0] == "start_capture" for c in cell.log)


@pytest.mark.parametrize("seeds", ["0", "20119-20120"])
def test_only_demo_seeds_are_recorded(seeds):
    with pytest.raises(SystemExit):
        expert_args("--seeds", seeds)


class Killed(SixCell):
    async def do_command(self, command, **kwargs):
        if "teleop_move" in command and any(c[0] == "start_capture" for c in self.log):
            await deliver(signal.SIGTERM)
        return await super().do_command(command, **kwargs)


def test_a_kill_mid_episode_stops_capture_and_teleop(tmp_path, monkeypatch, signals):  # noqa: F811
    cell = Killed()
    with pytest.raises(SystemExit, match="stopped by SIGTERM"):
        run_main(steer_expert, cell, tmp_path, monkeypatch, "--seeds", "21000-21001")
    assert [c[0] for c in cell.log][-2:] == ["stop_capture", "teleop_stop"]
    assert [c[0] for c in cell.log].count("start_capture") == 1
    assert not (tmp_path / "steer-episodes.jsonl").exists() and cell.closed_robot and not signals


def test_three_failed_seeds_in_a_row_stop_the_recording(tmp_path):
    cell = SixCell()

    def fail(point):
        raise RuntimeError("lost the machine at addr")

    cell.move_tool = fail
    with pytest.raises(SystemExit) as stopped:
        run_expert(cell, tmp_path, "--seeds", "20000-20009")
    assert "3 seeds in a row" in str(stopped.value) and "addr" not in str(stopped.value)
    assert not (tmp_path / "steer-episodes.jsonl").exists()


def test_five_episodes_not_done_in_a_row_stop_the_recording(tmp_path):
    cell = SixCell()
    cell.slips = 99  # every grasp misses, with nothing raising
    with pytest.raises(SystemExit) as stopped:
        run_expert(cell, tmp_path, "--seeds", "20000-20009")
    assert "5 episodes in a row" in str(stopped.value.code)
    assert [r["success"] for r in lines(tmp_path / "steer-episodes.jsonl")] == [False] * 5
    assert cell.log[-1][0] in ("stop_capture", "teleop_stop")
    cell.slips = 0
    run_expert(cell, tmp_path, "--seeds", "20000-20001")  # a rerun records them again
    assert [r["success"] for r in lines(tmp_path / "steer-episodes.jsonl")][5:] == [True, True]


def test_a_success_starts_the_count_of_episodes_not_done_again(tmp_path, monkeypatch):
    outcomes = iter([False] * 4 + [True] + [False] * 4)

    async def episode(robot, seed, *args):
        return {"seed": seed, "success": next(outcomes), "error": "not done: x", "seconds": 1.0}

    monkeypatch.setattr(steer_expert, "episode", episode)
    run_expert(SixCell(), tmp_path, "--seeds", "20000-20008")
    assert len(lines(tmp_path / "steer-episodes.jsonl")) == 9


def test_seeds_that_failed_before_do_not_stop_a_rerun(tmp_path, monkeypatch):
    failing = {20000, 20002, 20004, 20006, 20008}  # apart, so the first run gets through

    async def episode(robot, seed, *args):
        return {"seed": seed, "success": seed not in failing, "error": "not done: x", "seconds": 1.0}

    monkeypatch.setattr(steer_expert, "episode", episode)
    run_expert(SixCell(), tmp_path, "--seeds", "20000-20009")
    # the rerun skips the successes, so the five come back to back
    run_expert(SixCell(), tmp_path, "--seeds", "20000-20012")
    rows = lines(tmp_path / "steer-episodes.jsonl")
    assert [r["seed"] for r in rows[10:]] == [*sorted(failing), 20010, 20011, 20012]
    failing |= set(range(20013, 20030))  # fresh seeds still trip the stop, the old ones not counted
    with pytest.raises(SystemExit, match="5 episodes in a row"):
        run_expert(SixCell(), tmp_path, "--seeds", "20000-20029")
    assert lines(tmp_path / "steer-episodes.jsonl")[-1]["seed"] == 20017


# -- steer_labels.py ------------------------------------------------------------------


def steer_row(seed, tag, task, kind="sort", success=True, start=1_700_001_000.0):
    spans = [{"kind": "subtask", "text": "move up", "start": start, "end": start + 2.0}]
    return {"episode": f"episode:{tag}", "seed": seed, "plan_seed": seed, "kind": kind, "task": task,
            "success": success, "error": "", "sequence_window": [start, start + 2.0], "spans": spans}


SENTENCE = ("put the red block in the grey bin, then put the red block in the yellow bin, "
            "then put the blue block in the grey bin")


@pytest.mark.parametrize("task", [SENTENCE, "put the green block in the yellow bin"])
def test_a_sort_sentence_has_ten_other_wordings(task):
    said = steer_labels.sort_wordings(task)
    assert len(wordings.TRAIN) == len(steer_labels.SORT_TRAIN) == len(set(said)) == 10 and task not in said
    for text in said:
        assert re.findall(r"\b(red|green|blue)\b", text) == re.findall(r"\b(red|green|blue)\b", task), text
        assert re.findall(r"\b(grey|yellow)\b", text) == re.findall(r"\b(grey|yellow)\b", task), text
        assert "{" not in text


def test_the_package_holds_both_sets(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", episode_row(0, "a"), episode_row(1, "b", success=False))
    new = write_rows(tmp_path / "new.jsonl", steer_row(20000, "c", SENTENCE),
                     steer_row(21000, "d", steer.COMMAND_TASK, kind="branch"),
                     steer_row(20001, "e", SENTENCE, success=False))
    out = tmp_path / "labels"
    steer_labels.package(old, new, out)
    assert (out / "episodes.txt").read_text().split() == ["episode:a", "episode:c", "episode:d"]
    spans = pq.read_table(out / "sequence_annotations.parquet")
    assert spans["episode"].to_pylist() == ["episode:a"] * 3 + ["episode:c", "episode:d"]
    assert spans["camera"].null_count == spans.num_rows and set(spans["source"].to_pylist()) == {"script"}
    words = pq.read_table(out / "task_paraphrases.parquet")
    pairs = list(zip(words["task"].to_pylist(), words["text"].to_pylist()))
    old_pairs = {(b.task_text(o), t) for o in b.TRAIN_ORDERS for t in wordings.train_wordings(o)}
    assert set(pairs) == old_pairs | {(SENTENCE, t) for t in steer_labels.sort_wordings(SENTENCE)}
    assert len(pairs) == len(set(pairs))
    assert json.loads((out / "command_tasks.json").read_text()) == [steer.COMMAND_TASK]


def test_rehearsal_demos_stay_out_of_the_package(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", episode_row(0, "a"))
    rehearsed = [steer_row(seed, f"r{seed}", SENTENCE if seed < 24005 else steer.COMMAND_TASK)
                 for seed in (24000, 24004, 24010, 24015, 24020, 24024, 24030, 24033)]
    new = write_rows(tmp_path / "new.jsonl", steer_row(20000, "c", SENTENCE), *rehearsed)
    steer_labels.package(old, new, tmp_path / "out")
    assert (tmp_path / "out" / "episodes.txt").read_text().split() == ["episode:a", "episode:c"]
    spans = pq.read_table(tmp_path / "out" / "sequence_annotations.parquet")
    assert set(spans["episode"].to_pylist()) == {"episode:a", "episode:c"}
    with pytest.raises(SystemExit, match="no successful"):
        steer_labels.package(old, write_rows(tmp_path / "only.jsonl", *rehearsed), tmp_path / "none")


@pytest.mark.parametrize("torn", ["old.jsonl", "new.jsonl"])
def test_the_package_names_a_torn_line(tmp_path, torn):
    old = write_rows(tmp_path / "old.jsonl", episode_row(0, "a"))
    new = write_rows(tmp_path / "new.jsonl", steer_row(20000, "c", SENTENCE))
    with (tmp_path / torn).open("a") as f:
        f.write('{"seed": 1, "succ')
    with pytest.raises(SystemExit, match=f"{torn}.*line 2"):
        steer_labels.package(old, new, tmp_path / "out")


@pytest.mark.parametrize("rows, message", [
    ([steer_row(20000, "a", SENTENCE)], "episode:a"),  # the old set's tag
    ([steer_row(20000, "c", SENTENCE), steer_row(20001, "c", SENTENCE)], "episode:c"),
    ([steer_row(20000, "c", SENTENCE) | {"episode": None}], "seed 20000"),  # a dry run's row
    ([steer_row(20000, "c", "put the red block somewhere")], "episode:c"),
    ([steer_row(20000, "c", SENTENCE, success=False)], "no successful"),
])
def test_the_package_refuses_bad_episodes(tmp_path, rows, message):
    old = write_rows(tmp_path / "old.jsonl", episode_row(0, "a"))
    with pytest.raises(SystemExit, match=message):
        steer_labels.package(old, write_rows(tmp_path / "new.jsonl", *rows), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_training_script_reads_the_demos_labels(tmp_path):
    labels = train_labels()
    run_expert(SixCell(), tmp_path, "--seeds", "20001")
    run_expert(SixCell(), tmp_path, "--seeds", "22001")
    rows = lines(tmp_path / "steer-episodes.jsonl")
    steer_labels.package(write_rows(tmp_path / "old.jsonl", episode_row(0, "a")),
                         tmp_path / "steer-episodes.jsonl", tmp_path / "labels")
    spans, paraphrases = labels.load_package(tmp_path / "labels")
    command_tasks = labels.load_command_tasks(tmp_path / "labels")
    frames = []
    for row in rows:
        start, stop = row["sequence_window"]
        ticks = [start + 0.05 + i / 10 for i in range(int((stop - start) * 10))]  # capture lags
        frames.append((f"s{row['seed']}", [row["episode"]], ticks))
    joined = labels.join(spans, frames)
    assert [len(joined[i]) for i in range(2)] == [len(r["spans"]) for r in rows]
    tasks = [r["task"] for r in rows]
    words = labels.wordings(paraphrases, tasks, command_tasks)
    assert len(words[tasks[0]]) == 11 and words[steer.COMMAND_TASK] == [steer.COMMAND_TASK]
