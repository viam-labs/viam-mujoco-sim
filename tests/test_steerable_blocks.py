"""examples/language-blocks/steer.py: the two-bin, six-block scene."""

import asyncio
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace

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
report_module, steer_eval, steer_report = load("report"), load("steer_eval"), load("steer_report")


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


@pytest.mark.parametrize("flags", [[], ["--dry-run"]])
def test_the_start_is_held_on_camera_before_the_first_tick(tmp_path, flags):
    """The first frame comes 0.1 to 0.2 s after capture is started: the jaws must not be moving yet."""
    cell = SixCell()
    run_expert(cell, tmp_path, "--seeds", "23000", *flags)  # its first command moves the jaws at once
    plan = steer.episode_plan("recover", 23000, HOME)
    began = [i for i, c in enumerate(cell.log) if c[0] == "teleop_start"][-1]  # the episode's, not set_up's
    if not flags:
        began = next(i for i, c in enumerate(cell.log) if c[0] == "start_capture")
    jaws = next(i for i in range(began, len(cell.log)) if cell.log[i][0] in ("grab", "open"))
    held = moves(cell.log[began:jaws])  # the last of them is tick 0's own
    assert all(m == pytest.approx(list(plan.start.at)) for m in held)
    waited = cell.log[jaws][1] - cell.log[began][1]
    # without capture there is also the rest at the start between teleop_start and here
    assert waited >= 0.3 + (b.START_HOLD_S if flags else 0) - 1e-5
    assert steer_expert.LEAD_TICKS == 3
    if flags:
        return
    assert len(held) == steer_expert.LEAD_TICKS + 1
    (row,) = lines(tmp_path / "steer-episodes.jsonl")
    spans = row["spans"]
    assert spans[0]["start"] == cell.log[began][1] == row["sequence_window"][0]
    assert all(x["end"] == y["start"] for x, y in itertools.pairwise(spans))
    sent = [t for v, t, _ in cell.log[began:] if v == "teleop_move"][steer_expert.LEAD_TICKS:]
    assert [x["start"] for x in spans[1:]] == [sent[round(x.start_s * 10)] for x in plan.spans[1:]]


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


# -- steer_eval.py: the drawn commands and the rules -------------------------------------


OBEY = range(30000, 30048)
MAIN = ("move", "block", "jaws_or_bin")


def target_distances(state, command):
    """How far the tool is, sideways, from what the command is about: every block or bin that would do."""
    if command.verb == "move over" or (command.verb == "put" and state.held):
        return [math.dist(state.at[:2], steer.BINS[bin_named(command)])]
    if command.verb not in ("pick up", "put", "move above"):
        return []
    colour = next(c for c in b.COLOURS if f"{c} block" in command.text)
    names = [command.target] if " at [" in command.text else steer._outside(state, colour)
    return [math.dist(state.at[:2], state.blocks[n][:2]) for n in names]


def bin_named(command):
    return next(n for n in steer.BINS if f"{n} bin" in command.text)


def over_its_bin(state, command):
    """A put of the held block with the tool already over the bin: it needs no move at all."""
    return command.verb == "put" and state.held is not None and steer.bin_of(state.at) == bin_named(command)


def offers(state):
    """What obey may ask for in a state: allowed, not on do_not_send, and nothing too near to move towards."""
    return [c for c in steer.allowed(state)
            if not (c.verb == "close" and state.at[2] < b.LOW_MM) and not over_its_bin(state, c)
            and all(d >= 60 for d in target_distances(state, c))]


def types(state):
    """The commands of each of obey's three types."""
    commands = offers(state)
    return ([c for c in commands if c.verb in steer.DIRECTIONS],
            [c for c in commands if c.verb in ("pick up", "put", "move above")],
            [c for c in commands if c.verb in ("open", "close", "move over")])


def one_motion(block, jaws):
    return block.verb == "put" and jaws.verb == "move over" and bin_named(block) == bin_named(jaws)


def takes_all_three(state):
    move, block, jaws = types(state)
    return bool(move) and any(not one_motion(x, y) for x in block for y in jaws)


def clear(state, command):
    """The named block is at least 20 degrees from every other colour as seen from the tool, and no other block
    is 25 to 60 mm from the tool. Always so for a command that is not about a block on the table."""
    if command.verb not in ("pick up", "put", "move above") or command.target == state.held:
        return True
    colour = next(c for c in b.COLOURS if f"{c} block" in command.text)
    table = {n: p[:2] for n, p in state.blocks.items() if n != state.held and not steer.bin_of(p)}
    named = [command.target] if " at [" in command.text else [n for n in table if steer.colour_of(n) == colour]
    away = {n: math.dist(state.at[:2], p) for n, p in table.items()}
    heading = {n: math.degrees(math.atan2(p[1] - state.at[1], p[0] - state.at[0])) for n, p in table.items()}
    return (not any(25 <= away[n] < 60 for n in table if n not in named)
            and all(abs((heading[n] - heading[m] + 180) % 360 - 180) >= 20
                    for n in named for m in table
                    if away[m] > 25 and steer.colour_of(m) != steer.colour_of(n)))


def check_case(seed, state, command):
    assert state in [steer.start_state(seed + k * 100_000) for k in range(200)]
    texts = {steer.pointed(c, state) if " at [" in command.text else c.text for c in steer.allowed(state)}
    assert command.text in texts
    places = positions(state.blocks, state.held, state.at)
    assert not steer.done(command, state, places, state.held is not None,
                          100.0 if state.grip == b.OPEN else 0.0, state.at)
    assert all(d >= 60 for d in target_distances(state, command)), (seed, command.text)
    assert not (command.verb == "close" and state.at[2] < b.LOW_MM)  # commands.json's do_not_send


def obey_cases():
    return {(seed, c): steer_eval.obey_case(seed, c) for seed in OBEY for c in MAIN}


def test_obey_asks_three_safe_new_commands_of_each_pose_and_keeps_the_seeds_own_pose():
    cases = obey_cases()
    for (seed, condition), (state, command) in cases.items():
        check_case(seed, state, command)
        assert state == cases[seed, "move"][0]  # one start pose, three commands
        assert " at [" not in command.text
        assert command.verb in {c.verb for c in types(state)[MAIN.index(condition)]}
    for seed in OBEY:
        state = cases[seed, "move"][0]
        assert (state == steer.start_state(seed)) == takes_all_three(steer.start_state(seed)), seed
        assert not one_motion(cases[seed, "block"][1], cases[seed, "jaws_or_bin"][1]), seed
    assert sum(cases[s, "move"][0] == steer.start_state(s) for s in OBEY) >= 45


def test_obey_asks_each_verb_often_and_the_pose_does_not_give_it_away():
    cases = obey_cases()
    verbs = {c: Counter(cases[seed, c][1].verb for seed in OBEY) for c in MAIN}
    assert set(verbs["move"]) == set(steer.DIRECTIONS) and min(verbs["move"].values()) >= 5
    for seed in OBEY:  # evenly: no pose could take a direction asked two times less often
        state, command = cases[seed, "move"]
        for other in types(state)[0]:
            if steer._room(state, other.verb) >= 60:
                assert verbs["move"][command.verb] - verbs["move"][other.verb] <= 1, (seed, command.verb, other.verb)
    assert set(verbs["block"]) == {"pick up", "put", "move above"} and min(verbs["block"].values()) >= 12
    assert set(verbs["jaws_or_bin"]) == {"open", "close", "move over"} and min(verbs["jaws_or_bin"].values()) >= 9
    empty_closed = [s for s in OBEY if cases[s, "move"][0].grip == b.CLOSED and not cases[s, "move"][0].held]
    asked = Counter(cases[s, "jaws_or_bin"][1].verb for s in empty_closed)
    assert asked["move over"] >= len(empty_closed) // 2 and asked["open"] >= len(empty_closed) // 2
    assert any(cases[s, "block"][1].verb == "put" and cases[s, "block"][0].held for s in OBEY)


def test_obey_prefers_directions_with_room_and_blocks_that_stand_clear():
    cases = obey_cases() | {(s, "point"): steer_eval.obey_case(s, "point") for s in range(30100, 30120)}
    for (seed, condition), (state, command) in cases.items():
        if condition == "move" and any(steer._room(state, v) >= 60 for v in steer.DIRECTIONS):
            assert steer._room(state, command.verb) >= 60, (seed, command.verb)
        if condition in ("block", "point") and not clear(state, command):
            others = [c for c in types(state)[1] if c.verb == command.verb and " at [" not in command.text]
            assert not any(clear(state, c) for c in others), (seed, command.text)


def test_obey_never_asks_to_put_a_held_block_into_the_bin_it_is_over():
    cases = obey_cases()
    over = [(s, cases[s, "block"][1].text) for s in OBEY if over_its_bin(*cases[s, "block"])]
    assert not over


# every case the evaluation draws, and what of steer.py they rest on, one line each
DRAW_ALL = """
import sys
sys.path.insert(0, sys.argv[1])
import steer, steer_eval as E
home = (-134.0, 492.0, 332.0)
for condition, seeds in E.TESTS["obey"].items():
    for s in seeds:
        print("obey", condition, s, E.obey_case(s, condition))
for s in [*E.OBEY_SEEDS, *E.EXTRA_SEEDS]:
    print("start_state", s, steer.start_state(s))
for s in E.RECOVER_SEEDS:
    plan = steer.episode_plan("recover", s, home)
    print("recover plan", s, plan.start, plan.commands, plan.track.knots)
    for condition in E.TESTS["recover"]:
        trial = E.Recover(s, condition)
        print("recover", condition, s, trial.start, trial.pick)
for s in E.LONG_SEEDS:
    print("long", s, E.long_case(s), E.Long(s, "full", home).start)
for test in E.TESTS:
    args = E.parse_args(["a", "b", "c", "--controller", "vla", "--test", test])
    print("order", test, E.runs(args))
"""


def test_every_run_is_drawn_the_same_in_every_process():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    procs = [subprocess.Popen([sys.executable, "-c", DRAW_ALL, str(HERE)], env=env | {"PYTHONHASHSEED": str(seed)},
                              stdout=subprocess.PIPE, text=True) for seed in range(6)]
    first, *others = [p.communicate(timeout=300)[0].splitlines() for p in procs]
    assert all(p.returncode == 0 for p in procs) and len(first) > 400
    for seed, other in enumerate(others, 1):
        differ = [a.split(" (")[0] for a, z in zip(first, other) if a != z]
        assert len(other) == len(first) and not differ, (seed, differ)


class ExpertRun:
    """The scripted expert carrying out an obey case, lag seconds behind the stream, the blocks and the tool up
    to 1.5 mm from where the start state puts them."""

    def __init__(self, seed, condition, lag, noise):
        self.state, command = steer_eval.obey_case(seed, condition)
        rng = random.Random(f"noise {noise} {seed} {condition}")

        def off(point):  # noise 0: none
            return tuple(v + bool(noise) * rng.uniform(-1.5, 1.5) / math.sqrt(3) for v in point)

        blocks = {n: (*off(p[:2]), p[2]) for n, p in self.state.blocks.items()}
        state = replace(self.state, at=off(self.state.at), blocks=blocks)
        self.track, self.lag = b.Track([(0.0, state.at, state.yaw, state.grip)]), lag
        steer.perform(self.track, [], state, command, random.Random(f"expert {seed}"))
        self.places = positions(state.blocks, state.held, state.at)
        self.held = state.held
        self.trial = steer_eval.Obey(seed, condition)

    def seen(self, t):
        point, _, grip = self.track.sample(max(t - self.lag, 0.0))
        if grip == b.OPEN:
            if self.held:  # it falls
                x, y, _ = self.places[self.held]
                self.places = self.places | {self.held: [x, y, b.PLACE_Z_MM / 1000]}
            self.held = None
        elif self.held is None:  # a block where the jaws closed is between them
            self.held = next((n for n, p in self.places.items()
                              if math.dist([v * 1000 for v in p], point) < 10), None)
        places = self.places
        if self.held:
            places = places | {self.held: [point[0] / 1000, point[1] / 1000, (point[2] - 5) / 1000]}
            self.places = places
        return steer_eval.Seen(places, self.held is not None, 100.0 if grip == b.OPEN else 0.0, point)

    def succeeds(self):
        seen = self.seen(0.0)
        self.trial.begin(seen)
        for tick in range(1, 41):
            seen = self.seen(tick / 10)
            self.trial.step(tick / 10, seen)
            if self.trial.ended:
                break
        row = {}
        self.trial.score(row, seen, seen)
        return row["success"]


def test_the_scripted_expert_passes_every_obey_run_with_lag_and_noise():
    cases = [(s, c) for s in OBEY for c in MAIN] + [(s, "point") for s in range(30100, 30120)]
    failed = [(s, c, lag, noise, steer_eval.obey_case(s, c)[1].text)
              for s, c in cases for lag in (0.0, 0.5, 1.0) for noise in range(4)
              if not ExpertRun(s, c, lag, noise).succeeds()]
    assert not failed, (len(failed), failed[:8])


def test_still_and_point_have_twenty_runs_and_point_at_one_of_two():
    farther = 0
    for seed in range(30100, 30120):
        state, command = steer_eval.obey_case(seed, "still")
        assert command.text == "hold still" and state == steer.start_state(seed)
        state, command = steer_eval.obey_case(seed, "point")
        check_case(seed, state, command)
        assert " at [" in command.text and command.verb in ("pick up", "put", "move above")
        both = steer._outside(state, steer.colour_of(command.target))
        assert len(both) == 2 and command.target in both
        # far enough apart from here that going for the other one can't pass
        one, two = ([p - q for p, q in zip(state.blocks[n][:2], state.at)] for n in both)
        angle = math.degrees(math.acos(sum(p * q for p, q in zip(one, two)) / math.hypot(*one) / math.hypot(*two)))
        assert angle >= 45, (seed, angle)
        farther += command.target != steer._nearest(both, state)
    assert 5 <= farther <= 15


def place(x, y, z=30.0):
    return [x / 1000, y / 1000, z / 1000]


def world(**blocks):
    """True positions: the named blocks where given (x mm, y mm), the rest parked."""
    out = {n: [v / 1000 for v in p] for n, p in steer.PARKED.items()}
    return out | {n.replace("_", "-"): place(*xy) for n, xy in blocks.items()}


FROM = (500.0, -100.0, 200.0)


def moved(mm, heading, up=0.0):
    """FROM displaced mm along heading degrees (0 is +x), tilted up degrees."""
    flat = mm * math.cos(math.radians(up))
    return (FROM[0] + flat * math.cos(math.radians(heading)), FROM[1] + flat * math.sin(math.radians(heading)),
            FROM[2] + mm * math.sin(math.radians(up)))


def obeyed(command, end, places=None, done=False, furthest=None):
    state = state_of(FROM, b.OPEN, None, {})
    return steer_eval.obeyed(command, state, places or world(), FROM, end,
                             math.dist(FROM, end) if furthest is None else furthest, done)


def command_of(text, verb, target=None):
    return steer.Command(text, "goal", verb, target)


def test_a_direction_needs_40_mm_within_45_degrees():
    left = command_of("move left", "move left")  # +y
    assert obeyed(left, moved(40.1, 90)) and not obeyed(left, moved(39.9, 90))
    assert obeyed(left, moved(60, 90 + 44)) and not obeyed(left, moved(60, 90 + 46))
    assert obeyed(left, moved(60, 90, up=44)) and not obeyed(left, moved(60, 90, up=46))
    up = command_of("move up", "move up")
    assert obeyed(up, (500, -100, 241)) and not obeyed(up, (500, -100, 159))
    assert not obeyed(left, moved(60, -90))  # the other way


def test_a_block_command_is_met_by_moving_at_it_and_no_other():
    pick = command_of("pick up the red block", "pick up", "red-block")
    ahead = (700, -100)  # heading 0 from FROM
    places = world(red_block=ahead, green_block=(500, 100))  # green at heading 90
    assert obeyed(pick, moved(40.1, 0), places) and not obeyed(pick, moved(39.9, 0), places)
    assert obeyed(pick, moved(60, 44), places)
    assert not obeyed(pick, moved(60, 46), places)  # green is closer in angle from here
    alone = world(red_block=ahead)
    assert obeyed(pick, moved(60, 44), alone) and not obeyed(pick, moved(60, 46), alone)
    # height doesn't count: only the sideways travel
    assert not obeyed(pick, moved(60, 0, up=60), places)
    assert obeyed(pick, FROM, places, done=True)  # the command's own end will do
    # either block of the colour; a block in a bin is no one's target
    both = world(red_block=ahead, red_block_2=(500, -300), green_block=(500, 100))
    assert obeyed(pick, moved(60, 0), both) and obeyed(pick, moved(60, -90), both)
    binned = world(red_block=ahead, green_block=steer.BINS["grey"])
    assert obeyed(pick, moved(60, 40), binned)


def test_a_block_the_tool_starts_over_is_not_in_the_comparison():
    pick = command_of("pick up the red block", "pick up", "red-block")
    ahead = (700, -100)
    # 0, 1 and 20 mm from the tool, the last two just where it goes, 10 degrees off the red one
    for off in (0, 1, 20):
        places = world(red_block=ahead, green_block=moved(off, 10)[:2])
        assert obeyed(pick, moved(60, 10), places), off
    # farther off, it counts
    assert not obeyed(pick, moved(60, 10), world(red_block=ahead, green_block=moved(30, 10)[:2]))


def test_a_put_of_the_held_block_is_judged_on_the_bin():
    put = command_of("put the red block in the yellow bin", "put", "red-block")
    state = state_of(FROM, b.CLOSED, "red-block", {})
    places = world(red_block=FROM[:2], red_block_2=(500, 100))  # the other red lies to the left

    def met(end, done=False):
        return steer_eval.obeyed(put, state, places, FROM, end, math.dist(FROM, end), done)

    assert met(moved(60, -90)) and not met(moved(60, 90))  # to the yellow bin, not at the other red
    assert not met(moved(60, -90 + 46)) and not met(moved(39.9, -90))
    assert met(FROM, done=True)


def test_a_pointed_command_takes_only_the_block_pointed_at():
    pointed = command_of("pick up the red block at [1, 2]", "pick up", "red-block-2")
    places = world(red_block=(700, -100), red_block_2=(500, -300))
    assert obeyed(pointed, moved(60, -90), places) and not obeyed(pointed, moved(60, 0), places)


def test_a_bin_command_is_met_by_moving_at_that_bin():
    over = command_of("move over the yellow bin", "move over", "yellow")
    assert obeyed(over, moved(60, -90)) and not obeyed(over, moved(60, 90))
    assert not obeyed(over, moved(60, -90 + 46)) and not obeyed(over, moved(39.9, -90))


def test_the_jaws_must_move_and_hold_still_must_stay():
    for verb in ("open", "close"):
        command = command_of(f"{verb} the gripper", verb)
        assert obeyed(command, FROM, done=True) and not obeyed(command, moved(60, 0))
    still = command_of("hold still", "hold still")
    assert obeyed(still, moved(19.9, 0)) and not obeyed(still, moved(20.1, 0))
    assert not obeyed(still, FROM, furthest=25.0)  # out and back is not holding still


def test_long_is_six_clauses_one_block_of_each_colour_per_bin():
    orders = set()
    for seed in range(32000, 32048):
        blocks, clauses = steer_eval.long_case(seed)
        assert blocks == steer.layout(seed)
        assert sorted(clauses) == sorted(itertools.product(b.COLOURS, steer.BINS))
        orders.add(tuple(clauses))
        full = steer_eval.long_instruction(clauses)
        assert full.split(", then ") == [f"put the {c} block in the {n} bin" for c, n in clauses]
    assert len(orders) > 40


# -- steer_eval.py, against a fake controller --------------------------------------------


class Policy:
    """A vla:controller and its policy: act(cell, text, t) runs on every status poll, t seconds after the
    first streamed point, which comes first_point_s after start."""

    def __init__(self, cell, act=None, first_point_s=1.0):
        self.cell, self.act, self.first_point_s = cell, act or (lambda *_: None), first_point_s
        self.texts = []  # (seconds after the first streamed point, instruction)
        self.began = None
        self.text = ""
        self.stops = 0
        self.state = None  # overrides what status says
        self.fail = set()  # commands that raise

    def t(self):
        return self.cell.clock.monotonic() - self.began - self.first_point_s

    async def do_command(self, command, **kwargs):
        verb = command["command"]
        if verb in self.fail:
            raise RuntimeError(f"{verb} failed at sekrit")
        self.cell.log.append((verb, self.cell.clock.time(), command))
        if verb == "stop":
            self.began, self.stops = None, self.stops + 1
        elif verb == "start":
            self.began, self.text = self.cell.clock.monotonic(), command["task"]
            self.texts.append((0.0, self.text))
        elif verb == "set_instruction":
            self.text = command["text"]
            self.texts.append((self.t(), self.text))
        elif verb == "status":
            t = self.t()
            if t >= 0:
                self.act(self.cell, self.text, t)
            return {"state": self.state or ("running" if t >= -0.5 else "waiting_for_policy"),
                    "stream_points_sent": int(t * 10) + 1 if t >= 0 else 0, "last_error": ""}
        return {}


def evaluate(cell, policy, test, seed, condition):
    cell.resources["vla"] = policy
    args = steer_eval.parse_args(["addr", "id", "sekrit", "--controller", "vla", "--test", test])
    return asyncio.run(steer_eval.episode(cell, "vla", test, seed, condition, cell.clock, args))


def seed_of(condition, verb):
    return next(s for s in OBEY if steer_eval.obey_case(s, condition)[1].verb == verb)


def goes(direction, mm, at_s):
    """Moves the tool once, at_s after the first streamed point."""
    gone = []

    def act(cell, text, t):
        if t >= at_s - 1e-6 and not gone:
            gone.append(True)
            axis, sign = steer.DIRECTIONS[direction]
            to = list(cell.tool)
            to[axis] += sign * mm
            cell.move_tool(to)

    return act


def test_obey_counts_4_s_from_the_first_streamed_point():
    seed = seed_of("move", "move left")
    for at_s, met in ((3.8, True), (4.5, False)):
        cell = SixCell()
        row = evaluate(cell, Policy(cell, goes("move left", 60, at_s), first_point_s=3.0), "obey", seed, "move")
        assert (row["success"], row["error"]) == (met, ""), (at_s, row)
    assert (row["controller"], row["test"], row["condition"], row["seed"], row["verb"]) == (
        "vla", "obey", "move", seed, "move left")
    assert [c["text"] for c in row["commands"]] == ["move left"]


def test_a_run_sets_the_scene_up_first_and_ends_with_the_controller_stopped():
    seed = seed_of("block", "move above")
    state, _ = steer_eval.obey_case(seed, "block")
    cell = SixCell()
    policy = Policy(cell)
    row = evaluate(cell, policy, "obey", seed, "block")
    assert row["success"] is False and row["error"] == ""
    verbs = [v for v, _, _ in cell.log]
    start = verbs.index("start")
    assert verbs[0] == "stop" and "reset" in verbs[:start] and "teleop_stop" in verbs[:start]
    assert not {"reset", "set_prop_pose", "teleop_move", "teleop_start"} & set(verbs[start:])
    assert verbs[-1] == "stop" and policy.began is None
    assert cell.tool == pytest.approx(list(state.at))


def test_one_reading_of_a_commands_end_is_not_enough():
    seed = seed_of("jaws_or_bin", "open")

    class Blinks(SixCell):
        blink = 0

        async def is_holding_something(self, **kwargs):
            status = await super().is_holding_something()
            if self.blink:  # one reading of open jaws holding nothing
                self.blink -= 1
                status.is_holding_something, status.meta["jaw"] = False, 0.0
            return status

    cell = Blinks()
    once = []

    def act(c, text, t):
        if not once:
            once.append(True)
            c.blink = 1

    assert evaluate(cell, Policy(cell, act), "obey", seed, "jaws_or_bin")["success"] is False

    def opens(c, text, t):
        c.closed, c.held = False, None

    cell = SixCell()
    assert evaluate(cell, Policy(cell, opens), "obey", seed, "jaws_or_bin")["success"] is True


# a start with blocks of two colours or more
RECOVER = next(s for s in range(31000, 31048)
               if len({steer.colour_of(n) for n in steer.episode_plan("recover", s, HOME).start.blocks}) > 1)


def recover_case():
    plan = steer.episode_plan("recover", RECOVER, HOME)
    target = plan.spans[2].command.target
    return plan.start, target, f"pick up the {steer.colour_of(target)} block"


def lifts(cell, name):
    cell.closed, cell.held = True, name
    x, y, _ = cell.positions[name]
    cell.move_tool([x * 1000, y * 1000, 200.0])


def test_recover_left_on_pick_up_sends_nothing_else_and_succeeds_within_30_s():
    _, target, pick = recover_case()
    for at_s, met in ((29.0, True), (30.5, False)):
        cell = SixCell()
        policy = Policy(cell, lambda c, text, t, at_s=at_s: lifts(c, target) if t >= at_s else None)
        row = evaluate(cell, policy, "recover", RECOVER, "none")
        assert (row["success"], row["error"]) == (met, ""), (at_s, row)
        assert policy.texts == [(0.0, pick)]
    assert row["ended"] == "timeout"


def test_recover_wants_the_named_colour():
    start, target, _ = recover_case()
    other = next(n for n in start.blocks if steer.colour_of(n) != steer.colour_of(target))
    cell = SixCell()
    row = evaluate(cell, Policy(cell, lambda c, text, t: lifts(c, other)), "recover", RECOVER, "none")
    assert row["success"] is False


def obeys_recovery(cell, text, t):
    if text == "open the gripper" and t >= 1.0:
        cell.closed = False
    elif text == "move up":
        cell.move_tool([cell.tool[0], cell.tool[1], min(cell.tool[2] + 1.0, 330.0)])  # never at the top
    elif text.startswith("pick up") and not cell.closed:
        lifts(cell, recover_case()[1])


def test_recover_commands_each_follow_the_last_once_it_has_finished_or_after_5_s():
    start, _, pick = recover_case()
    cell = SixCell()
    policy = Policy(cell, obeys_recovery)
    row = evaluate(cell, policy, "recover", RECOVER, "commands")
    assert row["success"] is True, row
    assert [text for _, text in policy.texts] == ["open the gripper", "move up", pick]
    up, picked = policy.texts[1][0], policy.texts[2][0]
    assert 1.0 <= up <= 1.3 and picked - up == pytest.approx(5.0, abs=0.15)
    assert [c["text"] for c in row["commands"]] == ["open the gripper", "move up", pick]
    assert cell.tool[2] >= b.LOW_MM
    # both conditions start from the plan's start
    for condition in ("none", "commands"):
        cell = SixCell()
        evaluate(cell, Policy(cell), "recover", RECOVER, condition)
        assert cell.tool == pytest.approx(list(start.at)) and cell.closed and cell.held is None


def test_recover_never_asks_for_a_pick_while_the_jaws_are_closed_on_nothing():
    cell = SixCell()
    policy = Policy(cell)  # does nothing: the jaws stay closed
    row = evaluate(cell, policy, "recover", RECOVER, "commands")
    assert row["success"] is False
    said = [text for _, text in policy.texts]
    assert said[:3] == ["open the gripper", "move up", "open the gripper"]
    assert not any(text.startswith("pick up") for text in said)


class Sorter:
    """Does each put it is told, a step per poll: take the block nearest the tool, carry, release, rise. For
    the full instruction, the next clause not yet true."""

    def __init__(self, fumble=()):
        self.fumble = dict(fumble)  # (colour, bin) -> where its block ends up instead: a bin, or "lost"
        self.steps = []

    def binned(self, cell, colour, name):
        return any(steer.colour_of(n) == colour and steer.where(p) == name for n, p in cell.positions.items())

    def __call__(self, cell, text, t):
        if not self.steps:
            for colour, name in CLAUSE.findall(text):
                if not self.binned(cell, colour, name) and (colour, name) not in getattr(self, "given_up", set()):
                    free = [n for n, p in cell.positions.items()
                            if steer.colour_of(n) == colour and steer.where(p) == "table"]
                    if free:
                        self.steps = self.plan(cell, free[0], colour, name)
                        break
        if self.steps:
            self.steps.pop(0)(cell)

    def plan(self, cell, block, colour, name):
        goes_to = self.fumble.pop((colour, name), name)
        if goes_to != name:
            self.given_up = getattr(self, "given_up", set()) | {(colour, name)}
        x, y = (2000.0, 0.0) if goes_to == "lost" else steer.BINS[goes_to]

        def release(c):
            c.positions[block] = [x / 1000, y / 1000, 0.03]
            c.closed, c.held = False, None

        return [lambda c: lifts(c, block), lambda c: c.move_tool([x, y, 200.0]), release,
                lambda c: c.move_tool([x, y, 210.0])]


LONG = 32000


def long_run(condition, act, seed=LONG, **kwargs):
    cell = SixCell()
    policy = Policy(cell, act)
    return evaluate(cell, policy, "long", seed, condition, **kwargs), policy, cell


def put_text(colour, name):
    return f"put the {colour} block in the {name} bin"


@pytest.mark.parametrize("condition", ["full", "blocks", "blocks_recover"])
def test_long_places_six_blocks_from_one_layout(condition):
    blocks, clauses = steer_eval.long_case(LONG)
    row, policy, cell = long_run(condition, Sorter())
    assert (row["success"], row["placed"], row["wrong_bin"], row["lost"], row["ended"], row["error"]) == (
        True, 6, 0, 0, "complete", ""), row
    said = [text for _, text in policy.texts]
    assert said == ([steer_eval.long_instruction(clauses)] if condition == "full"
                    else [put_text(*c) for c in clauses])
    first = next(i for i, c in enumerate(cell.log) if c[0] == "start")
    for name, (x, y, _) in blocks.items():
        placed = [c["position"] for v, _, c in cell.log[:first] if v == "set_prop_pose" and c["prop"] == name]
        assert placed[-1][:2] == pytest.approx([x / 1000, y / 1000])


@pytest.mark.parametrize("fate", ["other bin", "lost"])
def test_long_moves_on_from_a_wrong_bin_or_a_lost_block_and_never_asks_again(fate):
    _, clauses = steer_eval.long_case(LONG)
    colour, name = clauses[0]
    other = next(n for n in steer.BINS if n != name)
    row, policy, _ = long_run("blocks", Sorter({(colour, name): "lost" if fate == "lost" else other}))
    said = [text for _, text in policy.texts]
    assert len(said) == len(set(said)) and said[:2] == [put_text(*c) for c in clauses[:2]]
    # the red in the wrong bin fills that bin's place, so it is never named there
    assert (put_text(colour, other) in said) == (fate == "lost")
    assert row["ended"] == "complete" and row["success"] is False
    assert (row["placed"], row["lost"]) == (5, int(fate == "lost"))


def test_long_does_not_count_a_block_still_in_the_gripper():
    places = world(red_block=steer.BINS["grey"], green_block=steer.BINS["yellow"])
    tool = (*steer.BINS["yellow"], 40.0)
    assert steer_eval.placed(places, True, tool) == {("red", "grey")}
    assert steer_eval.placed(places, False, tool) == {("red", "grey"), ("green", "yellow")}
    two = world(red_block=steer.BINS["grey"], red_block_2=steer.BINS["grey"])
    assert steer_eval.placed(two, False, tool) == {("red", "grey")}


class Misses(Sorter):
    """Closes on nothing at first, and stays so until told to open."""

    def __call__(self, cell, text, t):
        if not hasattr(self, "opened"):
            cell.closed = True
            if text == "open the gripper":
                self.opened = t
                cell.closed = False
            return
        if text != "move up":
            super().__call__(cell, text, t)


def test_long_recovers_after_3_s_closed_on_nothing_then_sends_the_put_again():
    _, clauses = steer_eval.long_case(LONG)
    row, policy, _ = long_run("blocks_recover", Misses())
    said = [text for _, text in policy.texts]
    assert said[:4] == [put_text(*clauses[0]), "open the gripper", "move up", put_text(*clauses[0])]
    assert policy.texts[1][0] == pytest.approx(3.0, abs=0.25)
    assert (row["placed"], row["recoveries"]) == (6, 1)
    for condition in ("full", "blocks"):
        row, policy, _ = long_run(condition, Misses())
        assert len(policy.texts) == 1 and (row["placed"], row["recoveries"], row["ended"]) == (0, 0, "timeout")
        assert row["seconds"] == pytest.approx(180.0, abs=1.5)


def test_long_does_not_recover_from_jaws_that_close_for_under_3_s():
    def act(cell, text, t):
        cell.closed = t < 2.8 or 3.0 < t < 5.8

    _, policy, _ = long_run("blocks_recover", act)
    assert len(policy.texts) == 1


# -- steer_eval.py: errors, reruns, signals -----------------------------------------------


def eval_args(*extra, test="recover"):
    return steer_eval.parse_args(["addr", "id", "sekrit", "--controller", "vla", "--test", test, *extra])


def run_eval(cell, policy, out, *extra, test="recover"):
    cell.resources["vla"] = policy
    asyncio.run(steer_eval.run(cell, eval_args(*extra, test=test), out, cell.clock))


def test_seeds_and_conditions_default_to_the_tests_own():
    def todo(test, *extra):
        return steer_eval.runs(eval_args(*extra, test=test))

    obey = todo("obey")
    assert len(obey) == 48 * 3 + 20 * 2 and len(set(obey)) == len(obey)
    assert [c for _, c in obey[:12]] != [obey[0][1]] * 12  # shuffled
    assert obey == todo("obey")  # the same order every time
    assert sorted(todo("recover")) == sorted(itertools.product(range(31000, 31048), ("none", "commands")))
    assert len(todo("long")) == 48 * 3
    assert sorted(todo("obey", "--condition", "move", "--seeds", "30000-30019")) == [
        (s, "move") for s in range(30000, 30020)]
    with pytest.raises(SystemExit):
        eval_args("--condition", "full")
    with pytest.raises(SystemExit):
        eval_args("--seeds", "10000", test="obey")


def test_a_failed_call_is_an_error_row_that_is_run_again_and_finished_runs_are_not(tmp_path, capsys):
    cell = SixCell()
    policy = Policy(cell)
    policy.fail = {"start"}
    run_eval(cell, policy, tmp_path, "--seeds", str(RECOVER), "--condition", "none")
    out = tmp_path / "steer-vla-recover.jsonl"
    (row,) = lines(out)
    assert row["success"] is False and "start failed" in row["error"] and row["ended"] == "error"
    assert "sekrit" not in out.read_text() + capsys.readouterr().out
    assert cell.log[-1][0] == "stop"
    for _ in range(2):
        cell = SixCell()
        policy = Policy(cell)
        run_eval(cell, policy, tmp_path, "--seeds", str(RECOVER), "--condition", "none")
    assert len(lines(out)) == 2 and lines(out)[1]["error"] == "" and not policy.texts


def test_three_errors_in_a_row_stop_the_evaluation(tmp_path):
    cell = SixCell()
    policy = Policy(cell)
    policy.fail = {"start"}
    with pytest.raises(SystemExit, match="3 runs in a row"):
        run_eval(cell, policy, tmp_path)
    assert len(lines(tmp_path / "steer-vla-recover.jsonl")) == 3


def test_a_controller_that_stops_with_an_error_fails_the_run(tmp_path):
    cell = SixCell()
    policy = Policy(cell, lambda c, text, t: setattr(policy, "state", "error") if t > 1 else None)
    row = evaluate(cell, policy, "recover", RECOVER, "none")
    assert (row["success"], row["ended"], row["error"]) == (False, "controller_error", "")
    cell = SixCell()
    policy = Policy(cell, first_point_s=1e9)
    row = evaluate(cell, policy, "recover", RECOVER, "none")
    assert "no point" in row["error"] and cell.log[-1][0] == "stop"
    cell = SixCell()
    policy = Policy(cell)
    policy.state = "stopped"
    assert "something else stopped it" in evaluate(cell, policy, "recover", RECOVER, "none")["error"]


def test_a_signal_mid_run_stops_the_controller(tmp_path, monkeypatch, signals):  # noqa: F811
    class Interrupted(Policy):
        async def do_command(self, command, **kwargs):
            reply = await super().do_command(command, **kwargs)
            if command["command"] == "status" and self.t() > 1:
                await deliver(signal.SIGTERM)
            return reply

    cell = SixCell()
    policy = Interrupted(cell)
    cell.resources["vla"] = policy
    with pytest.raises(SystemExit, match="SIGTERM"):
        run_main(steer_eval, cell, tmp_path, monkeypatch, "--controller", "vla", "--test", "recover")
    assert cell.log[-1][0] == "stop" and policy.began is None and cell.closed_robot
    assert not (tmp_path / "steer-vla-recover.jsonl").exists() and not signals


# -- steer_report.py ----------------------------------------------------------------------


def result(test, condition, seed, success, **more):
    return {"controller": "vla", "test": test, "condition": condition, "seed": seed, "success": success,
            "error": "", **more}


def obedience(misses, poses=48):
    """obey rows: misses maps a seed to the conditions it got wrong."""
    return [result("obey", c, s, c not in misses.get(s, ()), verb={"move": "move left", "block": "pick up",
                   "jaws_or_bin": "open"}[c]) for s in range(30000, 30000 + poses) for c in MAIN]


def verdict(rows, test):
    return next(line for line in steer_report.report(rows).splitlines() if line.startswith(f"Test {test}"))


def test_obedience_needs_80_percent_of_runs_and_70_percent_of_poses():
    # 14 poses miss one: 34/48 all three right (70.8%), 130/144 runs
    assert "PASS" in verdict(obedience({30000 + i: ["move"] for i in range(14)}), 1)
    # 15 miss: 33/48 (68.75%)
    assert "FAIL" in verdict(obedience({30000 + i: ["move"] for i in range(15)}), 1)
    # poses fine, runs not: 34 poses right, the other 14 miss two or three: 102 + ... under 80%
    few = {30000 + i: list(MAIN) for i in range(10)}  # 114/144 = 79.2%, 38/48 poses
    assert "FAIL" in verdict(obedience(few), 1)
    assert "incomplete" in verdict(obedience({}, poses=20), 1)
    text = steer_report.report(obedience({30000: ["move"]}) + [
        result("obey", "still", 30100, True, verb="hold still"),
        result("obey", "point", 30100, False, verb="put")])
    assert "| vla | move | move left | 47/48 |" in text
    assert "| vla | still | hold still | 1/1 |" in text and "| vla | point | put | 0/1 |" in text
    assert "squeeze 10" in text and "true simulator state" in text


def recovery(both, only_commands, only_none, neither=0):
    pairs = ([(True, True)] * both + [(False, True)] * only_commands + [(True, False)] * only_none
             + [(False, False)] * neither)
    return [result("recover", c, 31000 + i, ok) for i, pair in enumerate(pairs)
            for c, ok in zip(("none", "commands"), pair)]


def test_recovery_needs_20_points_and_p_under_005():
    assert "PASS" in verdict(recovery(10, 12, 0, 26), 3)  # +25 points
    assert "FAIL" in verdict(recovery(10, 9, 0, 29), 3)  # +18.75 points, p = 0.004
    assert "FAIL" in verdict(recovery(10, 20, 10, 8), 3)  # +20.8 points, p = 0.099
    assert "incomplete" in verdict(recovery(1, 12, 0, 1), 3)
    assert f"p = {report_module.mcnemar(12, 0):.4f}" in verdict(recovery(10, 12, 0, 26), 3)


def test_the_sign_flip_test_matches_a_known_example():
    # five pairs all one up: only all heads or all tails do as well, 2 of 32
    assert steer_report.sign_flip([1, 1, 1, 1, 1]) == pytest.approx(2 / 32, abs=0.01)
    assert steer_report.sign_flip([-1, -1, -1, -1, -1]) == steer_report.sign_flip([1, 1, 1, 1, 1])
    # 3, 1, -1: of the eight sign patterns only the two that give +-1 fall short of 3
    assert steer_report.sign_flip([3, 1, -1]) == pytest.approx(6 / 8, abs=0.02)
    assert steer_report.sign_flip([0, 0, 0]) == 1.0
    assert steer_report.sign_flip([1] * 48) == 1 / 10_001  # never 0
    assert steer_report.sign_flip([2, 1, 0, 1]) == steer_report.sign_flip([2, 1, 0, 1])  # a fixed seed


def long_rows(full, recover, n=48):
    return [result("long", c, 32000 + i, k == 6, placed=k, wrong_bin=0, lost=0, recoveries=0)
            for c, values in (("full", full), ("blocks_recover", recover)) for i, k in zip(range(n), values)]


def test_the_long_task_needs_one_more_block_and_p_under_005():
    assert "PASS" in verdict(long_rows([3] * 48, [4] * 48), 4)
    assert "FAIL" in verdict(long_rows([3] * 48, [4] * 40 + [3] * 8), 4)  # 0.83 of a block
    assert "FAIL" in verdict(long_rows([0, 6] * 24, [6, 2] * 24), 4)  # +1.0, p far over 0.05
    assert "incomplete" in verdict(long_rows([3] * 10, [6] * 10, 10), 4)


def test_the_report_keeps_each_runs_latest_good_row_and_judges_no_harm(tmp_path, capsys):
    rows = recovery(48, 0, 0)
    rows += [result("recover", "none", 31000, False, error="x")]
    assert "48/48" in steer_report.report(rows)
    harm = [{"controller": "vla", "condition": "seen", "seed": 12000 + i, "success": i < 32, "error": "",
             "order": list(b.COLOURS)} for i in range(48)]
    assert "PASS" in verdict(harm, 2)
    harm[0]["success"] = False
    assert "FAIL" in verdict(harm, 2)
    harm[0]["success"] = True
    path = write_rows(tmp_path / "eval-vla-seen.jsonl", *harm, {**harm[0], "seed": 10000})
    steer_report.main([str(path)])
    assert "32/48" in capsys.readouterr().out


@pytest.mark.parametrize("after_s", [0.0, 2.0])
def test_a_controller_that_stops_with_an_error_obeyed_nothing(after_s):
    seed = seed_of("move", "move left")
    cell = SixCell()

    move = goes("move left", 60, 0.0)

    def act(c, text, t):
        move(c, text, t)  # at the first point, so it has been seen by the time of a later error
        if t >= after_s:
            policy.state = "error"

    policy = Policy(cell, act, first_point_s=0.0)
    row = evaluate(cell, policy, "obey", seed, "move")
    assert (row["success"], row["ended"], row["error"]) == (False, "controller_error", ""), row


def test_runs_on_other_seeds_do_not_count():
    rows = recovery(48, 0, 0) + [result("recover", c, 9, False) for c in ("none", "commands")]
    assert "48/48" in steer_report.report(rows) and "48/49" not in steer_report.report(rows)


# -- steer_eval.py: held blocks in a recovery, readings that miss, policies that ignore words ---------------


class Grabs(Misses):
    """Misses, then takes `take` during "move up", and obeys from then on."""

    def __init__(self, take):
        super().__init__()
        self.take, self.took = take, False

    def __call__(self, cell, text, t):
        if text == "move up" and not self.took:
            lifts(cell, self.take)
            self.took = True
        super().__call__(cell, text, t)


def test_a_block_held_after_a_recovery_is_put_where_it_is_still_wanted():
    _, clauses = steer_eval.long_case(LONG)
    colour, name = clauses[0]
    row, policy, _ = long_run("blocks_recover", Grabs(f"{colour}-block"))
    said = [text for _, text in policy.texts]
    assert said[:4] == [put_text(colour, name), "open the gripper", "move up", put_text(colour, name)]
    assert (row["placed"], row["ended"]) == (6, "complete"), row
    # one of another colour: that colour's next clause
    other = next(c for c, _ in clauses if c != colour)
    wanted = next(n for c, n in clauses if c == other)
    row, policy, _ = long_run("blocks_recover", Grabs(f"{other}-block"))
    said = [text for _, text in policy.texts]
    assert said[:4] == [put_text(colour, name), "open the gripper", "move up", put_text(other, wanted)]
    assert (row["placed"], row["ended"]) == (6, "complete"), row


def test_a_held_block_with_no_open_place_goes_to_the_bin_without_its_colour():
    _, clauses = steer_eval.long_case(LONG)
    colour, name = clauses[0]
    other = next(n for n in steer.BINS if n != name)
    blocks = steer.layout(LONG)
    trial = steer_eval.Long(LONG, "blocks_recover", HOME)
    places = positions(blocks, None, HOME)
    seen = steer_eval.Seen(places, False, 100.0, HOME)
    assert trial.begin(seen) == put_text(colour, name)
    # the red went into the other bin: that place is filled, the one asked for is given up
    x, y = steer.BINS[other]
    places = places | {f"{colour}-block": [x / 1000, y / 1000, 0.03]}
    seen = steer_eval.Seen(places, False, 100.0, HOME)
    said = [text for t in (1, 2) if (text := trial.step(t, seen))]
    assert said and colour not in said[0]
    empty = steer_eval.Seen(places, False, 0.0, HOME)
    recovery = [text for t in (3, 4, 6) if (text := trial.step(t, empty))]
    assert recovery == ["open the gripper"]
    second = f"{colour}-block-2"
    held = steer_eval.Seen(places | {second: [HOME[0] / 1000, HOME[1] / 1000, HOME[2] / 1000]}, True, 40.0, HOME)
    said = [text for t in (12, 13, 18, 19, 20) if (text := trial.step(t, held))]
    assert said == ["move up", put_text(colour, name)]


def test_a_place_spoiled_during_a_recovery_is_not_asked_for_again_with_the_other_block_held():
    _, clauses = steer_eval.long_case(LONG)
    colour, name = clauses[0]
    other = next(n for n in steer.BINS if n != name)
    trial = steer_eval.Long(LONG, "blocks_recover", HOME)
    places = positions(steer.layout(LONG), None, HOME)
    trial.begin(steer_eval.Seen(places, False, 100.0, HOME))
    empty = steer_eval.Seen(places, False, 0.0, HOME)
    assert [text for t in (0, 1, 4) if (text := trial.step(t, empty))] == ["open the gripper"]
    # one block of the colour falls off the table, and the arm comes up with the other
    at = [v / 1000 for v in HOME]
    held = steer_eval.Seen(places | {f"{colour}-block": [2.0, 0.0, 0.03], f"{colour}-block-2": at}, True, 40.0, HOME)
    said = [text for t in (10, 11, 16, 17) if (text := trial.step(t, held))]
    assert said == ["move up", put_text(colour, other)]


def test_one_missed_holding_reading_does_not_send_a_pick_up_to_a_full_gripper():
    start, target, _ = recover_case()
    other = next(n for n in start.blocks if steer.colour_of(n) != steer.colour_of(target))

    class Flickers(SixCell):
        polls = 0

        async def is_holding_something(self, **kwargs):
            status = await super().is_holding_something()
            if self.held and self.clock.monotonic() >= self.miss_from:
                self.polls += 1
                if self.polls % 4 == 0:  # one reading in four misses
                    status.is_holding_something = False
            return status

    cell = Flickers()
    cell.miss_from = float("inf")

    def act(c, text, t):
        if text == "open the gripper":
            c.closed = False
        elif text == "move up" and c.held is None:
            lifts(c, other)
            c.miss_from = c.clock.monotonic()

    policy = Policy(cell, act)
    evaluate(cell, policy, "recover", RECOVER, "commands")
    assert [text for _, text in policy.texts] == ["open the gripper", "move up"]


def test_long_is_scored_on_two_readings_of_the_gripper():
    """A block held low over a bin is not in it, though the last reading misses it."""
    trial = steer_eval.Long(LONG, "full", HOME)
    x, y = steer.BINS["grey"]
    places = world(red_block=(x, y))
    held = steer_eval.Seen(places, True, 40.0, (x, y, 35.0))
    missed = steer_eval.Seen(places, False, 40.0, (x, y, 35.0))
    for readings, filled in (((held, missed), 0), ((missed, held), 0), ((missed, missed), 1)):
        row = {}
        trial.score(row, readings[1], readings[0])
        assert row["placed"] == filled, readings


def towards(cell, x, y, z, mm=15.0):
    """One poll's travel towards a point, at about 150 mm/s."""
    away = math.dist(cell.tool, (x, y, z))
    f = min(1.0, mm / away) if away else 0.0
    cell.move_tool([a + f * (z_ - a) for a, z_ in zip(cell.tool, (x, y, z))])


def nearest_block(cell):
    places = [[v * 1000 for v in p] for n, p in cell.positions.items()
              if n != cell.held and steer.where(p) == "table"]
    if not places:
        return
    x, y, _ = min(places, key=lambda p: math.dist(p[:2], cell.tool[:2]))
    towards(cell, x, y, b.GRASP_Z_MM)


def let_go(cell):
    cell.closed, cell.held = False, None


def toggles():
    had = []

    def act(cell, text, t):
        nearest_block(cell)
        if not had:
            had.append(cell.closed)
        if had[0]:
            let_go(cell)
        else:
            cell.closed = True

    return act


# policies that never read the instruction
DEAF = {"still": lambda: None,
        "down": lambda: lambda cell, text, t: towards(cell, *cell.tool[:2], b.GRASP_Z_MM),
        "open": lambda: lambda cell, text, t: let_go(cell),
        "nearest": lambda: lambda cell, text, t: nearest_block(cell),
        "toggle": toggles}


@pytest.mark.parametrize("name", DEAF)
def test_a_policy_that_ignores_words_is_far_under_the_obedience_gate(name):
    rows = {}
    for seed in OBEY:
        for condition in MAIN:
            cell = SixCell()
            rows[seed, condition] = evaluate(cell, Policy(cell, DEAF[name]()), "obey", seed, condition)
    assert not any(r["error"] for r in rows.values())
    runs = sum(r["success"] for r in rows.values())
    poses = sum(all(rows[s, c]["success"] for c in MAIN) for s in OBEY)
    print(f"{name}: {runs}/144 runs, {poses}/48 poses")
    assert runs < 0.6 * 144 and poses < 0.25 * 48


# -- steer_report.py: what else it shows and skips ---------------------------------------------------------


def test_the_report_counts_controller_errors_per_condition():
    rows = recovery(48, 0, 0)
    rows[0]["ended"] = rows[2]["ended"] = "controller_error"
    text = steer_report.report(rows)
    assert "controller errors" in text
    assert "| vla | none | 48/48 | 100% (93-100%) | 2 |" in text and "| vla | commands | 48/48 | 100% (93-100%) | 0 |" in text
    rows = obedience({})
    rows[0]["ended"] = "controller_error"
    assert "| vla | move | move left | 48/48 | 100% (93-100%) | 1 |" in steer_report.report(rows)
    rows = long_rows([3] * 48, [4] * 48)
    rows[0]["ended"] = "controller_error"
    assert "| vla | full | 48 | 3.00 | 0 | 0 | 0 | 0 | 1 |" in steer_report.report(rows)


def test_a_self_driven_run_is_not_a_no_harm_run():
    harm = [{"controller": "vla", "condition": "seen", "seed": 12000 + i, "success": True, "error": "",
             "order": list(b.COLOURS), "self_driven": False} for i in range(48)]
    later = [{**r, "success": False, "self_driven": True} for r in harm]
    assert "48/48" in verdict(harm + later, 2)


# -- steer_report.py: what the headlines rest on -----------------------------------------------------------


def points(succeeded):
    return [result("obey", "point", s, s in succeeded, verb="put") for s in steer_eval.EXTRA_SEEDS]


@pytest.mark.parametrize("succeeded, split", [
    (set(steer_eval.EXTRA_SEEDS), "nearer 8/8, farther 12/12"),
    ({30101}, "nearer 1/8, farther 0/12"),
    ({30107}, "nearer 0/8, farther 1/12"),  # 63.3 mm against 63.1: a tie, counted as farther
])
def test_point_runs_are_split_by_whether_the_target_was_the_nearer_block(succeeded, split):
    text = steer_report.report(points(succeeded))
    assert split in text and "tie" in text


def test_no_point_runs_no_split():
    assert "farther" not in steer_report.report(obedience({}))


def test_the_long_task_also_shows_what_one_command_at_a_time_and_recovery_each_add():
    rows = long_rows([3] * 48, [5] * 48)
    rows += [result("long", "blocks", 32000 + i, False, placed=4, wrong_bin=0, lost=0, recoveries=0)
             for i in range(48)]
    text = steer_report.report(rows)
    assert "PASS: blocks_recover places +2.00 blocks over full" in verdict(rows, 4)
    assert "blocks over full +1.00 on 48 paired seeds, sign-flip p <= 0.0001" in text
    assert "blocks_recover over blocks +1.00 on 48 paired seeds, sign-flip p <= 0.0001" in text
    assert "p <= 0.0001" in verdict(rows, 4)
    assert "p = 1.0000" in verdict(long_rows([3] * 48, [3] * 48), 4)


def test_the_report_says_how_to_read_the_obey_headline():
    text = steer_report.report(obedience({}))
    assert "as if independent" in verdict(obedience({}), 1)
    assert "heading the right way" in text and "within 4 s" in text
    assert "README's controller configuration sets squeeze 10" in text


def test_controllers_on_different_seeds_are_compared_on_the_shared_ones():
    ours = obedience({}) + recovery(48, 0, 0)
    theirs = [{**r, "controller": "base", "success": False} for r in ours if r["seed"] % 1000 < 20]
    text = steer_report.report(ours + theirs)
    assert "Same seeds only, obey (60 runs): base 0/60, vla 60/60" in text
    assert "Same seeds only, recover none (20 runs): base 0/20, vla 20/20" in text
    assert "Same seeds only, recover commands (20 runs): base 0/20, vla 20/20" in text
    both = ours + [{**r, "controller": "base"} for r in ours]
    assert "Same seeds only" not in steer_report.report(both)


def test_runs_left_out_for_their_seeds_are_counted():
    rows = recovery(48, 0, 0) + [result("recover", c, 9, False) for c in ("none", "commands")]
    rows.append({"controller": "vla", "condition": "seen", "seed": 10000, "success": True, "error": "",
                 "order": list(b.COLOURS)})
    assert "3 run(s) outside the tests' seeds or conditions left out." in steer_report.report(rows)
    assert "left out" not in steer_report.report(recovery(48, 0, 0))


@pytest.mark.parametrize("name, row", [
    ("steer-episodes.jsonl", {"seed": 20000, "success": True}),
    ("other.jsonl", {"seed": 20000, "success": True}),
    ("steer-dry.jsonl", {"controller": "vla", "condition": "seen", "seed": 1, "error": ""}),
])
def test_the_report_refuses_a_file_that_is_not_results_by_name(tmp_path, name, row):
    path = write_rows(tmp_path / name, row)
    with pytest.raises(SystemExit, match=f"{name}: not test results"):
        steer_report.main([str(path)])


def test_the_position_table_says_what_its_columns_count():
    row = {"controller": "vla", "condition": "seen", "seed": 1, "order": ["red"], "correct": 1, "success": True,
           "error": "", "self_driven": False, "picks": [{"colour": "red", "wanted": "red"}]}
    text = report_module.report([row])
    assert "bounced out" in text.split("1st block")[1] and "binned block" in text
