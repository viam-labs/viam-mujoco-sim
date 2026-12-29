"""examples/language-blocks: the orders, layouts, wordings, the expert's planned motion, the scoring and the
scene config."""

import asyncio
import base64
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import signal
import sys
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import example_path
from PIL import Image
from test_parcel_sort import MODELS, component
from viam.media.utils.pil import pil_to_viam_image
from viam.media.video import CameraMimeType
from viam.proto.common import Pose

from mujoco_module.models.camera import MujocoCamera

CELL_MODELS = {**MODELS, "viam-labs:mujoco-sim:camera": MujocoCamera}
HOME = (-134.0, 492.0, 332.0)  # about the UR5e's tool point at its own home


def load(name):
    spec = importlib.util.spec_from_file_location(f"language_{name}", example_path("language-blocks.json").parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


blocks, wordings = load("blocks"), load("wordings")
expert, evaluate = load("expert"), load("eval")
packaging, report = load("package_labels"), load("report")


# -- tasks and seeds ----------------------------------------------------------------


def test_orders_and_the_held_out_ones():
    assert blocks.COLOURS == ("red", "green", "blue")
    assert len(set(blocks.ORDERS)) == len(blocks.ORDERS) == 15
    assert all(len(set(o)) == len(o) and set(o) <= set(blocks.COLOURS) for o in blocks.ORDERS)
    assert blocks.HELD_OUT == {("blue", "red"), ("green", "blue"), ("green", "red", "blue"), ("blue", "green", "red")}
    assert len(blocks.TRAIN_ORDERS) == 11
    assert set(blocks.TRAIN_ORDERS) == set(blocks.ORDERS) - blocks.HELD_OUT


def test_training_orders_put_every_colour_at_every_position():
    for length in (1, 2, 3):
        for position in range(length):
            seen = {o[position] for o in blocks.TRAIN_ORDERS if len(o) == length}
            assert seen == set(blocks.COLOURS), (length, position)


def test_task_text():
    assert blocks.task_text(("red",)) == "put the red block in the bin"
    assert blocks.task_text(("red", "blue", "green")) == (
        "put the red block in the bin, then the blue block, then the green block")


def test_layouts_are_apart_clear_of_the_bin_reachable_and_repeatable():
    assert blocks.MIN_GAP_MM >= 100  # closer, the closing jaws shove a neighbour
    bx, by = blocks.BIN_MM
    for seed in range(200):
        layout = blocks.layout(seed)
        assert layout == blocks.layout(seed) and set(layout) == set(blocks.COLOURS)
        points = [(x, y) for x, y, _ in layout.values()]
        for i, a in enumerate(points):
            assert all(math.dist(a, b) >= max(90, blocks.MIN_GAP_MM) for b in points[i + 1:])
        for x, y, yaw in layout.values():
            assert -45 <= yaw <= 45
            # a turned 50 mm cube reaches 36 mm from its centre
            assert max(abs(x - bx), abs(y - by)) > blocks.BIN_HALF_MM + 36
            assert 300 < math.hypot(x, y) < 700  # the UR5e holds the tool down here
    assert len({tuple(blocks.layout(s).values()) for s in range(200)}) == 200


def test_blocks_spawn_clear_of_every_layout():
    # a script places the blocks one at a time, so none may land on one still at its spawn pose
    cfg = json.loads(example_path("language-blocks.json").read_text())
    props = next(c for c in cfg["components"] if c["name"] == "sim-world")["attributes"]["props"]
    for prop in props:
        x, y = (v * 1000 for v in prop["position"][:2])
        outside = math.hypot(max(blocks.AREA_X_MM[0] - x, 0, x - blocks.AREA_X_MM[1]),
                             max(blocks.AREA_Y_MM[0] - y, 0, y - blocks.AREA_Y_MM[1]))
        assert outside >= 90


def test_seed_ranges():
    ranges = [blocks.seeds(s) for s in (blocks.TRAIN_SEEDS, blocks.PROBE_SEEDS, blocks.BASELINE_SEEDS, blocks.EVAL_SEEDS)]
    assert (blocks.TRAIN_SEEDS, blocks.PROBE_SEEDS, blocks.BASELINE_SEEDS, blocks.EVAL_SEEDS) == (
        "0-599", "5000-5021", "6000-6019", "10000-10049")
    assert [len(r) for r in ranges] == [600, 22, 20, 50]
    assert len(set().union(*ranges)) == sum(len(r) for r in ranges)
    assert blocks.seeds("7") == range(7, 8)


def test_order_for_cycles_through_the_list():
    orders = blocks.TRAIN_ORDERS
    assert [blocks.order_for(s, orders) for s in range(11)] == orders
    assert blocks.order_for(5000, orders) == orders[5000 % 11]


# -- the expert's plan --------------------------------------------------------------


def spans_of(spans, kind):
    return [s for s in spans if s.kind == kind]


def cover(spans, track):
    assert spans[0].start_s == 0 and spans[-1].end_s == track.t
    for a, b in itertools.pairwise(spans):
        assert a.end_s == b.start_s
    assert all(s.end_s > s.start_s for s in spans)


def on_ticks(t):
    return t * 10 == pytest.approx(round(t * 10), abs=1e-6)  # the 10 Hz capture ticks


def grip_changes(track):
    """(time, point, yaw, grip) at each knot where the gripper changes."""
    return [b for a, b in zip(track.knots, track.knots[1:]) if a[3] != b[3]]


@pytest.mark.parametrize("order", blocks.ORDERS)
def test_spans_follow_the_task_and_cover_the_track(order):
    track, spans = blocks.plan(order, 3, HOME)
    assert {s.kind for s in spans} == {"subtask", "motion"}
    subtasks, motions = spans_of(spans, "subtask"), spans_of(spans, "motion")
    assert [s.text for s in subtasks] == [
        text for c in order for text in (f"pick up the {c} block", f"put the {c} block in the bin")]
    cover(subtasks, track)
    cover(motions, track)
    assert all(on_ticks(s.start_s) and on_ticks(s.end_s) for s in spans)
    assert len(blocks.MOTIONS) <= 10 and {s.text for s in motions} <= set(blocks.MOTIONS)


def test_subtasks_change_when_the_block_is_lifted_and_the_bin_is_cleared():
    order = ("blue", "red", "green")
    track, spans = blocks.plan(order, 11, HOME)
    subtasks = spans_of(spans, "subtask")
    changes = grip_changes(track)
    assert [c[3] for c in changes] == [blocks.CLOSED, blocks.OPEN] * 3
    for i in range(3):
        close, release = changes[2 * i], changes[2 * i + 1]
        pick, put = subtasks[2 * i], subtasks[2 * i + 1]
        assert pick.start_s < close[0] < put.start_s < release[0] < put.end_s
        assert track.sample(put.start_s)[0][2] > blocks.BIN_RIM_MM + blocks.BLOCK_MM  # lifted
        assert track.sample(put.end_s)[0][2] > blocks.BIN_RIM_MM + blocks.BLOCK_MM  # out of the bin


def test_motion_texts_match_what_the_arm_does():
    track, spans = blocks.plan(("green", "red"), 4, HOME)
    starts = [(x, y) for x, y, _ in blocks.layout(4).values()]
    for s in spans_of(spans, "motion"):
        if s.text == "move above the block":
            assert track.sample(s.end_s)[0][:2] in starts
        elif s.text == "move over the bin":
            x, y, _ = track.sample(s.end_s)[0]
            assert max(abs(x - blocks.BIN_MM[0]), abs(y - blocks.BIN_MM[1])) < blocks.BIN_HALF_MM
        (p0, _, g0), (p1, _, g1) = track.sample(s.start_s), track.sample(s.end_s - 0.05)
        if s.text == "move down":
            assert p1[2] <= p0[2] and math.dist(p0[:2], p1[:2]) < 1e-6
        elif s.text == "move up":
            assert p1[2] > p0[2] and math.dist(p0[:2], p1[:2]) < 1e-6
        elif s.text == "close the gripper":
            assert p0 == p1 and g0 == g1 == blocks.CLOSED
        elif s.text == "open the gripper":
            assert p0 == p1 and g0 == g1 == blocks.OPEN


def test_the_grasps_are_on_the_blocks_at_their_yaw_and_the_releases_over_the_bin():
    order = ("green", "blue", "red")
    for seed in range(20):
        layout = blocks.layout(seed)
        track, _ = blocks.plan(order, seed, HOME)
        changes = grip_changes(track)
        for colour, close in zip(order, changes[::2]):
            x, y, yaw = layout[colour]
            assert close[1][:2] == (x, y) and close[2] == yaw
            assert blocks.TABLE_TOP_MM < close[1][2] < blocks.TABLE_TOP_MM + blocks.BLOCK_MM
            # settled there, turned, before the jaws close
            point, turned, grip = track.sample(close[0] - blocks.SETTLE_S)
            assert point == pytest.approx(close[1]) and (turned, grip) == (pytest.approx(yaw), blocks.OPEN)
        releases = [c[1] for c in changes[1::2]]
        for i, p in enumerate(releases):
            assert max(abs(p[0] - blocks.BIN_MM[0]), abs(p[1] - blocks.BIN_MM[1])) < blocks.BIN_HALF_MM - 36
            assert p[2] > blocks.BIN_RIM_MM + blocks.BLOCK_MM / 2
            assert all(math.dist(p[:2], q[:2]) > 80 for q in releases[i + 1:])  # not onto each other


def test_every_sideways_move_clears_the_blocks_and_the_bin():
    for seed in range(50):
        track, _ = blocks.plan(("red", "green", "blue"), seed, HOME)
        for a, b in zip(track.knots, track.knots[1:]):
            if math.dist(a[1][:2], b[1][:2]) > 1e-6:
                assert min(a[1][2], b[1][2]) > blocks.BIN_RIM_MM + blocks.BLOCK_MM


def test_yaw_and_position_interpolate_between_knots():
    track = blocks.Track([(0.0, (0.0, 0.0, 0.0), 0.0, blocks.OPEN), (2.0, (10.0, 0.0, 20.0), 30.0, blocks.OPEN),
                          (2.0, (10.0, 0.0, 20.0), 30.0, blocks.CLOSED), (3.0, (10.0, 0.0, 20.0), 30.0, blocks.CLOSED)])
    assert track.sample(0.5) == ((2.5, 0.0, 5.0), 7.5, blocks.OPEN)
    assert track.sample(2.0) == ((10.0, 0.0, 20.0), 30.0, blocks.CLOSED)
    assert track.sample(99.0) == ((10.0, 0.0, 20.0), 30.0, blocks.CLOSED)


def test_the_plan_starts_at_home_and_is_followable():
    track, _ = blocks.plan(("red", "green", "blue"), 0, HOME)
    assert track.knots[0] == (0.0, HOME, 0.0, blocks.OPEN)
    for a, b in zip(track.knots, track.knots[1:]):
        if b[0] > a[0]:
            assert math.dist(a[1], b[1]) / (b[0] - a[0]) <= blocks.SPEED_MM_S + 1e-6
            assert abs(b[2] - a[2]) / (b[0] - a[0]) <= blocks.YAW_DEG_S + 1e-6


def test_seeds_vary_the_approach_height_and_the_path():
    order = ("red", "green")
    assert blocks.plan(order, 5, HOME) == blocks.plan(order, 5, HOME)
    heights, offsets = set(), set()
    for seed in range(20):
        track, spans = blocks.plan(order, seed, HOME)
        above = next(s for s in spans_of(spans, "motion") if s.text == "move above the block")
        heights.add(round(track.sample(above.end_s)[0][2]))
        # how far the first carry bows from the straight line between its ends
        over = next(s for s in spans_of(spans, "motion") if s.text == "move over the bin")
        a, b = track.sample(over.start_s)[0], track.sample(over.end_s)[0]
        leg = [k[1] for k in track.knots if over.start_s < k[0] < over.end_s]
        t = sum((leg[0][i] - a[i]) * (b[i] - a[i]) for i in range(3)) / math.dist(a, b) ** 2
        offsets.add(round(math.dist(leg[0], [a[i] + t * (b[i] - a[i]) for i in range(3)])))
    assert len(heights) > 10 and len(offsets) > 10


# -- the varied plan ------------------------------------------------------------------


def test_the_unvaried_plan_is_the_one_the_ceiling_baseline_and_probe_were_measured_with():
    digest = hashlib.sha256()
    for order in blocks.ORDERS:
        for seed in (0, 1, 86, 599, 5000):
            digest.update(repr(blocks.plan(order, seed, HOME)).encode().replace(b"language_blocks.", b""))
    # generated with the code at fb8c5f0
    assert digest.hexdigest() == "999f3a76308a4b6076ec04625668160b0e1f45be62e57ea3f84d3b1b776e46c2"


@pytest.fixture(scope="module")
def varied_plans():
    return [(order, seed, *blocks.plan(order, seed, HOME, varied=True))
            for order in blocks.TRAIN_ORDERS for seed in range(200)]


def inside(value, bounds):
    return bounds[0] - 1e-9 <= value <= bounds[1] + 1e-9


def in_start_region(p):
    return inside(p[0], blocks.START_X_MM) and inside(p[1], blocks.START_Y_MM)


def approaches(spans, track):
    """(the knot each approach starts from, the knots it moves through)."""
    for s in spans_of(spans, "motion"):
        if s.text == "move above the block":
            before = [k for k in track.knots if k[0] <= s.start_s][-1]
            yield before, [k for k in track.knots if s.start_s < k[0] <= s.end_s]


def test_the_variation_has_the_measured_values():
    assert blocks.VARIED_START_P == 0.75 and blocks.BUMP_P == 0.5
    assert (blocks.START_X_MM, blocks.START_Y_MM, blocks.START_Z_MM) == ((340, 660), (-260, 100), (100, 330))
    assert blocks.VARIED_APPROACH_MM == blocks.BUMP_Z_MM == (100, 230)
    assert (blocks.BUMP_AT, blocks.BUMP_SIDE_MM, blocks.BUMP_SPEED_MM_S) == ((0.3, 0.9), (40, 100), 300)
    assert blocks.LOW_MM == 100 and blocks.APPROACH_MM == (170, 230)


def test_a_varied_plan_is_repeatable_and_labelled_as_before(varied_plans):
    assert blocks.plan(("red",), 9, HOME, varied=True) == blocks.plan(("red",), 9, HOME, varied=True)
    for order, seed, track, spans in varied_plans[::7]:
        plain = blocks.plan(order, seed, HOME)[1]
        assert [(s.kind, s.text) for s in spans] == [(s.kind, s.text) for s in plain]
        cover(spans_of(spans, "subtask"), track)
        cover(spans_of(spans, "motion"), track)
        assert all(on_ticks(k[0]) for k in track.knots)


def test_a_varied_plan_starts_at_home_a_quarter_of_the_time_and_else_in_the_start_region(varied_plans):
    starts = [track.knots[0] for _, seed, track, _ in varied_plans]
    away = [k for k in starts if k[1] != HOME]
    assert 0.18 < 1 - len(away) / len(starts) < 0.32
    assert all(k == (0.0, HOME, blocks.HOME_YAW_DEG, blocks.OPEN) for k in starts if k[1] == HOME)
    for t, p, yaw, grip in away:
        assert t == 0 and grip == blocks.OPEN and in_start_region(p) and inside(p[2], blocks.START_Z_MM)
        assert abs(yaw) <= blocks.MAX_YAW_DEG
    for i, (low, high) in enumerate((blocks.START_X_MM, blocks.START_Y_MM, blocks.START_Z_MM)):
        values = [k[1][i] for k in away]
        assert min(values) < low + 20 and max(values) > high - 20


def test_a_varied_approach_stays_up_and_ends_in_a_vertical_descent_on_the_block(varied_plans):
    heights = []
    for order, seed, track, spans in varied_plans:
        layout = blocks.layout(seed)
        downs = [s for s in spans_of(spans, "motion") if s.text == "move down"][::2]  # the other half are releases
        for colour, (before, knots), down in zip(order, approaches(spans, track), downs, strict=True):
            x, y, yaw = layout[colour]
            above = knots[-1]
            assert above[1][:2] == (x, y) and above[2] == yaw
            assert all(k[1][2] >= blocks.LOW_MM for k in (before, *knots))
            assert inside(above[1][2], blocks.VARIED_APPROACH_MM)
            heights.append(above[1][2])
            descent = [k for k in track.knots if down.start_s < k[0] <= down.end_s]
            assert all(k[1][:2] == (x, y) and k[2] == yaw for k in descent)
            assert descent[0][1][2] == blocks.GRASP_Z_MM
    assert min(heights) < 110 and max(heights) > 220


def test_a_varied_plan_still_lifts_and_carries_high(varied_plans):
    for _, _, track, spans in varied_plans:
        motions = spans_of(spans, "motion")
        for s in motions:
            if s.text in ("move up", "move over the bin"):
                assert inside(track.sample(s.end_s)[0][2], (blocks.APPROACH_MM[0], math.inf))
            if s.text == "move over the bin":
                assert all(k[1][2] >= blocks.APPROACH_MM[0] for k in track.knots if s.start_s <= k[0] <= s.end_s)


def test_half_the_approaches_are_bumped_sideways_and_come_back(varied_plans):
    total, sides, from_outside = 0, [], 0
    for _, _, track, spans in varied_plans:
        for before, knots in approaches(spans, track):
            total += 1
            if len(knots) == 1:
                continue
            on_the_way, bumped, above = knots
            a, q = np.array(before[1]), np.array(on_the_way[1])
            line = np.array(above[1]) - a
            f = float((q - a) @ line / (line @ line))
            assert inside(f, blocks.BUMP_AT) and q == pytest.approx(a + f * line)
            assert inside(bumped[1][2], blocks.BUMP_Z_MM)
            sides.append(math.dist(q[:2], bumped[1][:2]))
            if in_start_region(q):
                assert in_start_region(bumped[1])
            else:
                from_outside += 1
    assert 0.46 < len(sides) / total < 0.54 and from_outside > 100
    assert all(inside(side, blocks.BUMP_SIDE_MM) for side in sides)
    assert min(sides) < 45 and max(sides) > 95


def test_a_bump_near_the_edge_is_shortened_or_turned_back_to_stay_inside():
    east, north = 0.0, math.pi / 2
    assert blocks.sideways(500, -80, east, 90) == pytest.approx((590, -80))  # room to spare
    assert blocks.sideways(600, -80, east, 90) == pytest.approx((660, -80))  # shortened
    assert blocks.sideways(630, -80, east, 90) == pytest.approx((540, -80))  # under 40 left: the other way
    assert blocks.sideways(500, 90, north, 70) == pytest.approx((500, 20))
    # across a corner neither way has 40: towards the middle of the region
    x, y = blocks.sideways(345, 95, math.pi / 4, 70)
    assert math.dist((x, y), (345, 95)) == pytest.approx(70) and in_start_region((x, y))
    assert math.atan2(y - 95, x - 345) == pytest.approx(math.atan2(-80 - 95, 500 - 345))
    # outside the region (on the way from home or the bin) it goes where it was drawn
    assert blocks.sideways(100, 300, east, 80) == pytest.approx((180, 300))
    assert blocks.sideways(500, 250, north, 80) == pytest.approx((500, 330))
    for px, py in itertools.product(range(340, 661, 5), range(-260, 101, 5)):
        for k in range(24):
            for side in blocks.BUMP_SIDE_MM:
                end = blocks.sideways(px, py, k * math.tau / 24, side)
                assert in_start_region(end) and inside(math.dist((px, py), end), blocks.BUMP_SIDE_MM)


def test_the_plan_says_when_each_bump_pushes(varied_plans):
    for _, _, track, spans in varied_plans:
        legs = [(knots[0][0], knots[1][0]) for _, knots in approaches(spans, track) if len(knots) == 3]
        assert track.bumps == legs
    assert any(track.bumps for _, _, track, _ in varied_plans)
    assert blocks.plan(("red", "green", "blue"), 3, HOME)[0].bumps == []


def test_a_varied_track_is_followable_and_only_the_bump_is_fast(varied_plans):
    fast = 0
    for _, _, track, spans in varied_plans:
        bumped = {knots[1][0] for _, knots in approaches(spans, track) if len(knots) == 3}
        for a, b in itertools.pairwise(track.knots):
            if b[0] > a[0]:
                speed = math.dist(a[1], b[1]) / (b[0] - a[0])
                assert speed <= (blocks.BUMP_SPEED_MM_S if b[0] in bumped else blocks.SPEED_MM_S) + 1e-6
                assert abs(b[2] - a[2]) / (b[0] - a[0]) <= blocks.YAW_DEG_S + 1e-6
                fast += speed > blocks.SPEED_MM_S + 1
    assert fast


def test_a_varied_approach_often_moves_sideways_down_low(varied_plans):
    """The point of the change: low and not yet over the block must happen."""
    low = set()
    for order, seed, track, spans in varied_plans:
        for before, knots in approaches(spans, track):
            if any(math.dist(a[1][:2], b[1][:2]) > 1 and min(a[1][2], b[1][2]) < blocks.APPROACH_MM[0]
                   for a, b in itertools.pairwise([before, *knots])):
                low.add((order, seed))
    assert len(low) / len(varied_plans) > 0.6


# -- scoring --------------------------------------------------------------------------


def on_table():
    return [0.45, -0.1, 0.03]


def in_bin():
    return [blocks.BIN_MM[0] / 1000, blocks.BIN_MM[1] / 1000, 0.035]


def test_binned_is_inside_the_bin():
    x, y = (v / 1000 for v in blocks.BIN_MM)
    positions = {"red": in_bin(), "green": [x, y, 0.13], "blue": [x, y - 0.15, 0.03]}
    assert blocks.binned(positions) == {"red"}  # green is still held over it, blue is beside it
    assert blocks.binned({"red": [x + 0.1, y - 0.1, 0.085], "green": on_table()}) == {"red"}  # stacked


def score(order, *updates):
    s = blocks.OrderScore(order)
    for binned in updates:
        s.update(set(binned))
    return s.success, s.correct


def test_order_score():
    order = ("red", "blue")
    assert score(order) == (False, 0)
    assert score(order, [], ["red"], ["red"], ["red", "blue"]) == (True, 2)
    assert score(order, ["red"]) == (False, 1)
    assert score(order, ["blue"], ["blue", "red"]) == (False, 0)  # wrong order, though both end up in
    assert score(order, ["red"], ["red", "green"], ["red", "green", "blue"]) == (False, 1)  # an extra block
    assert score(order, ["red"], ["red", "blue"], ["red", "blue", "green"]) == (False, 2)  # an extra one after
    assert score(order, ["red", "blue"]) == (False, 0)  # both at once: no order to credit
    assert score(order, ["red"], ["red", "blue"], ["red"]) == (False, 2)  # one came out again
    assert score(order, ["red"], [], ["red"], ["red", "blue"]) == (True, 2)  # a bounce isn't a new block
    # blue went in while red was out, so red going back makes the final placement blue then red
    assert score(order, ["red"], [], ["blue"]) == (False, 1)
    assert score(order, ["red"], [], ["blue"], ["blue", "red"]) == (False, 1)


# -- wordings -------------------------------------------------------------------------


@pytest.mark.parametrize("order", blocks.ORDERS)
def test_wordings(order):
    train, held = wordings.train_wordings(order), wordings.held_out_wordings(order)
    assert len(train) == 10 and len(held) == 5
    everything = [*train, *held, blocks.task_text(order)]
    assert len(set(everything)) == 16
    for text in everything:
        said = [w for w in text.replace(",", " ").split() if w in blocks.COLOURS]
        assert said == list(order), text


def test_wordings_differ_between_orders():
    texts = Counter(t for o in blocks.ORDERS for t in wordings.train_wordings(o) + wordings.held_out_wordings(o))
    assert max(texts.values()) == 1


# -- the scene ------------------------------------------------------------------------


def test_scene_config():
    cfg = json.loads(example_path("language-blocks.json").read_text())
    items = {item["name"]: item for item in cfg["components"]}
    for item in cfg["components"]:
        if item["model"] in CELL_MODELS:
            CELL_MODELS[item["model"]].validate_config(component(item))
    assert items["pick-arm"]["attributes"]["asset"] == "ur5e"
    assert items["pick-gripper"]["attributes"]["asset"] == "robotiq_2f85"
    for cam in ("scene-cam", "wrist-cam"):
        assert (items[cam]["attributes"]["width"], items[cam]["attributes"]["height"]) == (640, 480)
    props = {p["name"]: p for p in items["sim-world"]["attributes"]["props"]}
    assert set(props) == set(blocks.PROPS.values()) and list(blocks.PROPS) == list(blocks.COLOURS)
    assert all(p["scale"] == [0.05, 0.05, 0.05] for p in props.values())
    bin_frame = items["bin"]["frame"]["translation"]
    assert (bin_frame["x"], bin_frame["y"]) == blocks.BIN_MM
    assert bin_frame["z"] + 80 * items["bin"]["attributes"]["scale"][2] == blocks.BIN_RIM_MM
    assert 150 * items["bin"]["attributes"]["scale"][0] / 2 == blocks.BIN_HALF_MM
    table = items["table"]["frame"]
    assert table["translation"]["z"] + table["geometry"]["z"] / 2 == blocks.TABLE_TOP_MM
    services = {s["name"]: s for s in cfg["services"]}
    assert services["data-manager"]["attributes"]["capture_control_sensor"]["name"] == "capture-control"
    assert any(m.get("module_id") == "viam:capture-control" for m in cfg["modules"])
    wanted = {("pick-arm", "JointPositions"), ("pick-arm", "EndPosition"), ("pick-gripper", "DoCommand"),
              ("scene-cam", "GetImages"), ("wrist-cam", "GetImages")}
    controlled = {(r["resource_name"], r["method"]) for r in items["capture-control"]["attributes"]["resources"]}
    captured = {(n, m["method"]) for n, item in items.items() for s in item.get("service_configs", [])
                for m in s["attributes"]["capture_methods"]}
    assert controlled == captured == wanted
    gripper = items["pick-gripper"]["service_configs"][0]["attributes"]["capture_methods"][0]
    assert gripper["additional_params"] == {"docommand_input": {"get": True}}


# -- the live scripts, against fake robot resources -----------------------------------


class FakeClock:
    """Time moves only when something sleeps or a fake takes time."""

    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def time(self):
        return 1_700_000_000.0 + self.t

    async def sleep(self, seconds):
        self.t += max(seconds, 0.0)


class Cell:
    """The world, gripper, motion, arm, cameras and capture sensor in one: a closed gripper at a block holds
    it, the block follows the tool, and an opened one drops it where it is."""

    def __init__(self, clock=None):
        self.clock = clock or FakeClock()
        self.positions = {c: [0.71, -0.18, 0.03] for c in blocks.COLOURS}
        self.tool = list(HOME)
        self.closed = False
        self.held = None
        self.log = []  # capture and teleop commands, with the time
        self.move_takes = lambda n: 0.0
        self.moves = 0
        self.fail_move_at = None
        self.grip_slips = False  # the jaws close but hold nothing
        self.image = Image.new("RGB", (640, 480))
        self.resources = {}

    def get_component(self, name):
        return self.resources.get(name.name, self)

    get_service = get_component

    # world
    async def do_command(self, command, **kwargs):
        verb = command.get("command")
        if verb == "reset":
            self.tool, self.closed, self.held = list(HOME), False, None
        elif verb == "set_prop_pose":
            self.positions[command["prop"].removesuffix("-block")] = list(command["position"])
        elif verb == "get_prop_pose":
            return {"pose": {"position": list(self.positions[command["prop"].removesuffix("-block")])}}
        elif "start_capture" in command or "stop_capture" in command:
            self.log.append(("start_capture" if "start_capture" in command else "stop_capture",
                             self.clock.time(), command))
        elif "teleop_stop" in command:
            self.log.append(("teleop_stop", self.clock.time(), command))
        elif "teleop_start" in command:
            self.log.append(("teleop_start", self.clock.time(), command))
        elif "teleop_move" in command:
            self.moves += 1
            if self.moves == self.fail_move_at:
                raise RuntimeError("teleop fell over")
            self.log.append(("teleop_move", self.clock.time(), command))
            pose = json.loads(command["teleop_move"])["pose"]
            self.move_tool([pose.get(k, 0.0) for k in "xyz"])
            self.clock.t += self.move_takes(self.moves)
        elif command.get("get"):
            return {"position": 0.0 if self.closed else 100.0}
        return {}

    def move_tool(self, point):
        self.tool = list(point)
        if self.held:
            self.positions[self.held] = [point[0] / 1000, point[1] / 1000, (point[2] - 5) / 1000]

    # gripper
    async def grab(self, **kwargs):
        self.closed = True
        for colour, p in self.positions.items():
            if not self.grip_slips and math.dist([v * 1000 for v in p], self.tool) < 10:
                self.held = colour
        return True

    async def open(self, **kwargs):
        if self.held:
            x, y, _ = self.positions[self.held]
            self.positions[self.held] = [x, y, 0.035]
        self.closed, self.held = False, None

    async def is_holding_something(self, **kwargs):
        jaw = 0.8 if self.closed else 0.0  # as the sim gripper says it: the joint, and its two ends
        return SimpleNamespace(is_holding_something=self.held is not None,
                               meta={"jaw": jaw, "open": 0.0, "closed": 0.8})

    # motion
    async def get_pose(self, component, frame, **kwargs):
        x, y, z = self.tool
        return SimpleNamespace(pose=Pose(x=x, y=y, z=z, o_z=-1, theta=180))

    # arm
    async def get_joint_positions(self, **kwargs):
        return SimpleNamespace(values=[0.0, -90.0, 90.0, -90.0, -90.0, 0.0])

    # camera
    async def get_images(self, **kwargs):
        return [pil_to_viam_image(self.image, CameraMimeType.PNG)], None


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def expert_args(*extra):
    return expert.parse_args(["addr", "id", "sekrit", *extra])


def run_expert(cell, out, *extra):
    asyncio.run(expert.run(cell, expert_args(*extra), out, cell.clock))


def capturing(cell):
    """Whether an episode is being recorded, or has been: not while the arm runs to its start."""
    return any(c[0] == "start_capture" for c in cell.log)


# -- expert.py ------------------------------------------------------------------------


def test_capture_records_tags_spans_and_success(tmp_path):
    cell = Cell()
    run_expert(cell, tmp_path, "--seeds", "3-4")
    rows = lines(tmp_path / "episodes.jsonl")
    starts = [c for c in cell.log if c[0] == "start_capture"]
    assert len(rows) == len(starts) == 2
    for row, (_, _, command), seed in zip(rows, starts, (3, 4)):
        order = blocks.order_for(seed, blocks.TRAIN_ORDERS)
        assert (row["seed"], tuple(row["order"]), row["task"]) == (seed, order, blocks.task_text(order))
        assert row["success"] is True and row["correct"] == len(order)
        assert row["episode"].startswith("episode:")
        uuid.UUID(row["episode"].removeprefix("episode:"))
        assert command["tags"] == [f"cmd:{row['task']}", f"seed:{seed}", row["episode"]]
        assert command["frequency_hz"] == 10
    assert rows[0]["episode"] != rows[1]["episode"]
    text = (tmp_path / "episodes.jsonl").read_text()
    assert "sekrit" not in text and "addr" not in text


def test_spans_take_their_times_from_the_ticks_sent_and_cover_the_capture(tmp_path):
    cell = Cell()
    cell.move_takes = lambda n: 0.35 if n % 7 == 0 else 0.0  # ticks that fall behind the plan
    run_expert(cell, tmp_path, "--seeds", "7")
    (row,) = lines(tmp_path / "episodes.jsonl")
    order = blocks.order_for(7, blocks.TRAIN_ORDERS)
    track, planned = blocks.plan(order, 7, HOME, varied=True)
    start = next(t for verb, t, _ in cell.log if verb == "start_capture")
    stop = [t for verb, t, _ in cell.log if verb == "stop_capture"][-1]  # not the ones before the episode
    began = next(i for i, c in enumerate(cell.log) if c[0] == "start_capture")
    sent = [t for verb, t, _ in cell.log[began:] if verb == "teleop_move"]
    assert row["sequence_window"] == [start, stop]
    assert stop - start > track.t + 1  # the slow ticks really stretched it
    for kind in ("subtask", "motion"):
        got = [s for s in row["spans"] if s["kind"] == kind]
        want = [s for s in planned if s.kind == kind]
        assert [s["text"] for s in got] == [s.text for s in want]
        assert got[0]["start"] == start and got[-1]["end"] == stop
        assert all(a["end"] == b["start"] for a, b in itertools.pairwise(got))
        for g, w in zip(got[1:], want[1:]):
            assert g["start"] == sent[round(w.start_s * 10)]
    assert min(b - a for a, b in itertools.pairwise(sent)) >= 0.1 - 1e-6  # late ticks don't come in bursts


def test_an_exception_still_stops_capture_and_teleop(tmp_path, capsys):
    class Falls(Cell):
        async def do_command(self, command, **kwargs):
            if "teleop_move" in command and capturing(self) and self.fail_move_at is None:
                self.fail_move_at = self.moves + 20
            return await super().do_command(command, **kwargs)

    cell = Falls()
    run_expert(cell, tmp_path, "--seeds", "0")
    assert [c[0] for c in cell.log][-2:] == ["stop_capture", "teleop_stop"]
    assert not (tmp_path / "episodes.jsonl").exists()
    out = capsys.readouterr().out
    assert "teleop fell over" in out and "not recorded: 0" in out


@pytest.mark.parametrize("flags", [[], ["--no-capture"], ["--probe", "pol"]])
def test_capture_is_stopped_at_startup_and_before_every_episode(tmp_path, flags):
    cell = Cell()
    cell.resources["pol"] = FakePolicy(cell)
    run_expert(cell, tmp_path, "--seeds", "5000-5001" if flags else "0-1", *flags)
    verbs = [c[0] for c in cell.log if c[0] != "teleop_move"]
    assert verbs[0] == "stop_capture"
    first, second = [i for i, v in enumerate(verbs) if v == "teleop_start"]
    assert verbs[:first].count("stop_capture") >= 2  # at startup and for the episode
    after_first = verbs[first + 1:second]
    assert after_first.count("stop_capture") >= (1 if flags else 2)  # a capture's own end doesn't count


def test_a_failed_seed_is_skipped_and_recorded_on_the_next_run(tmp_path, capsys):
    cell = Cell()
    cell.fail_move_at = 20
    run_expert(cell, tmp_path, "--seeds", "0-2")
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [1, 2]
    packaging.package(tmp_path / "episodes.jsonl", tmp_path / "labels")
    assert len((tmp_path / "labels" / "episodes.txt").read_text().split()) == 2
    assert "not recorded: 0" in capsys.readouterr().out
    run_expert(cell, tmp_path, "--seeds", "0-2")
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [1, 2, 0]


def test_three_failed_seeds_in_a_row_stop_the_expert(tmp_path):
    cell = Cell()

    def fail(point):
        raise RuntimeError("lost the machine at addr")

    cell.move_tool = fail
    with pytest.raises(SystemExit) as stopped:
        run_expert(cell, tmp_path, "--seeds", "0-9")
    assert "3 seeds in a row" in str(stopped.value) and "addr" not in str(stopped.value)
    assert [c[0] for c in cell.log].count("teleop_start") == 3
    assert cell.log[-1][0] == "stop_capture"
    assert not (tmp_path / "episodes.jsonl").exists()


def test_a_seed_that_works_resets_the_failure_count(tmp_path):
    class Flaky(Cell):
        tries = 0

        async def do_command(self, command, **kwargs):
            if "teleop_start" in command:
                self.tries += 1
                if self.tries % 3:  # fails, fails, works
                    raise RuntimeError("dropped")
            return await super().do_command(command, **kwargs)

    run_expert(Flaky(), tmp_path, "--seeds", "0-5")
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [2, 5]


def test_a_failed_stop_capture_is_retried_and_the_episode_kept(tmp_path):
    class Flaky(Cell):
        failures = 0

        async def do_command(self, command, **kwargs):
            if "stop_capture" in command and self.log and self.log[-1][0] == "teleop_move" and self.failures < 2:
                self.failures += 1
                raise RuntimeError("dropped")
            return await super().do_command(command, **kwargs)

    cell = Flaky()
    run_expert(cell, tmp_path, "--seeds", "0")
    assert cell.failures == 2 and [c[0] for c in cell.log][-2:] == ["stop_capture", "teleop_stop"]
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [0]


@pytest.mark.parametrize("hangs", ["teleop_move", "stop_capture", "get_prop_pose", "grab"])
def test_a_hung_rpc_fails_the_seed_instead_of_the_whole_capture(tmp_path, monkeypatch, capsys, hangs):
    class Hung(Cell):
        async def do_command(self, command, **kwargs):
            started = capturing(self)
            if started and (hangs in command or command.get("command") == hangs):
                await asyncio.sleep(3600)
            return await super().do_command(command, **kwargs)

        async def grab(self, **kwargs):
            if hangs == "grab":
                await asyncio.sleep(3600)
            return await super().grab()

    monkeypatch.setattr(expert.b, "RPC_S", 0.05, raising=False)
    cell = Hung()
    ends = pytest.raises(SystemExit) if hangs == "stop_capture" else contextlib.nullcontext()
    with ends:
        asyncio.run(asyncio.wait_for(expert.run(cell, expert_args("--seeds", "0"), tmp_path, cell.clock), 10))
    assert not (tmp_path / "episodes.jsonl").exists()
    assert "TimeoutError" in capsys.readouterr().out
    assert any(c[0] == "teleop_stop" for c in cell.log[2:])


# -- signals ---------------------------------------------------------------------------


@pytest.fixture
def signals():
    """SIGTERM and SIGHUP are only noted while the test runs, so a script that doesn't handle one doesn't take
    pytest down."""
    caught = []
    before = {s: signal.signal(s, lambda n, _: caught.append(n)) for s in (signal.SIGTERM, signal.SIGHUP)}
    yield caught
    for s, handler in before.items():
        signal.signal(s, handler)


async def deliver(sig):
    os.kill(os.getpid(), sig)
    await asyncio.sleep(0.05)  # the loop runs the handler, and a cancel lands here


def run_main(module, cell, tmp_path, monkeypatch, *argv):
    async def connect(args):
        return cell

    async def close():
        cell.closed_robot = True

    cell.close = close
    monkeypatch.setattr(module.b, "connect", connect)
    monkeypatch.setattr(module.b, "Clock", lambda: cell.clock)
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["script", "addr", "kid", "sekrit", *argv])
    asyncio.run(module.main())


class Signalled(Cell):
    """Signals the process at the named command, and takes a while to stop capture."""

    def __init__(self, at):
        super().__init__()
        self.at = dict(at)  # command -> signal
        self.stopped = 0  # stop_captures that finished

    async def do_command(self, command, **kwargs):
        for key in list(self.at):
            if key in command and (key not in ("stop_capture", "teleop_move") or capturing(self)):
                await deliver(self.at.pop(key))
        if "stop_capture" in command:
            await asyncio.sleep(0.02)
            self.stopped += 1
        return await super().do_command(command, **kwargs)


@pytest.mark.parametrize("at", [
    {"teleop_move": signal.SIGTERM},
    {"teleop_move": signal.SIGHUP},
    {"teleop_move": signal.SIGHUP, "stop_capture": signal.SIGTERM},  # a second one during the cleanup
    {"stop_capture": signal.SIGTERM},  # the first one during the cleanup
])
def test_a_signal_still_stops_capture_and_teleop(tmp_path, monkeypatch, signals, at):
    cell = Signalled(at)
    with pytest.raises(SystemExit, match="stopped by SIG"):
        run_main(expert, cell, tmp_path, monkeypatch, "--seeds", "0-3")
    assert [c[0] for c in cell.log][-2:] == ["stop_capture", "teleop_stop"]
    assert [c[0] for c in cell.log].count("start_capture") == 1
    assert cell.stopped == sum(c[0] == "stop_capture" for c in cell.log)  # none cut off
    assert not (tmp_path / "episodes.jsonl").exists() and cell.closed_robot and not signals


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_a_signal_still_stops_the_controller(tmp_path, monkeypatch, signals, sig):
    cell = Cell()

    async def signalled(c):
        await deliver(sig)

    controller = cell.resources["ctl"] = FakeController(cell, [idle, signalled])
    with pytest.raises(SystemExit, match=f"stopped by {sig.name}"):
        run_main(evaluate, cell, tmp_path, monkeypatch, "--controller", "ctl", "--condition", "seen")
    assert controller.commands[-1][1]["command"] == "stop" and len(controller.sent("start")) == 1
    assert not list(tmp_path.glob("*.jsonl")) and cell.closed_robot and not signals


class Broken(Cell):
    """One cleanup call fails after the episode is under way: stop_capture every time, teleop_stop once. A signal
    arrives mid-episode or during the first failing call."""

    def __init__(self, broken, sig=None, during=False):
        super().__init__()
        self.broken, self.sig, self.during = broken, sig, during
        self.failed = 0
        self.signalled = False
        self.tried = []  # cleanup calls, failed ones too

    async def do_command(self, command, **kwargs):
        moving = capturing(self)
        if "teleop_move" in command and self.sig and not self.during and moving and not self.signalled:
            self.signalled = True
            await super().do_command(command)
            await deliver(self.sig)
            return {}
        verb = next((v for v in ("stop_capture", "teleop_stop") if v in command), None)
        if verb and moving:
            self.tried.append(verb)
            if verb == self.broken and (verb == "stop_capture" or not self.failed):
                if self.during and not self.failed:
                    await deliver(self.sig)
                self.failed += 1
                raise RuntimeError(f"{verb} dropped")
        return await super().do_command(command, **kwargs)


WARNING = "CAPTURE MAY STILL BE ON"


@pytest.mark.parametrize("during", [False, True], ids=["before the cleanup", "during the failing call"])
@pytest.mark.parametrize("broken", ["stop_capture", "teleop_stop"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_failing_cleanup_does_not_lose_the_signal(tmp_path, monkeypatch, signals, capsys, sig, broken, during):
    cell = Broken(broken, sig, during)
    with pytest.raises(BaseException) as stopped:
        run_main(expert, cell, tmp_path, monkeypatch, "--seeds", "0-3")
    if sig == signal.SIGINT:
        assert stopped.type is KeyboardInterrupt
    else:
        assert stopped.type is SystemExit and str(stopped.value) == f"stopped by {sig.name}"
    assert [c[0] for c in cell.log].count("start_capture") == 1
    # every step was still attempted
    assert cell.tried == ["stop_capture"] * (3 if broken == "stop_capture" else 1) + ["teleop_stop"]
    assert not (tmp_path / "episodes.jsonl").exists() and cell.closed_robot and not signals
    out = capsys.readouterr()
    assert (WARNING in out.out + out.err) is (broken == "stop_capture")


@pytest.mark.parametrize("seeds", ["0", "0-1"])
def test_a_run_whose_last_stop_capture_failed_warns_and_exits_non_zero(tmp_path, capsys, seeds):
    cell = Broken("stop_capture")
    with pytest.raises(SystemExit) as stopped:
        run_expert(cell, tmp_path, "--seeds", seeds)
    assert stopped.value.code not in (None, 0)
    out = capsys.readouterr()
    assert WARNING in out.out + out.err


def test_a_stop_capture_that_gets_through_later_is_not_warned_about(tmp_path, capsys):
    class Recovers(Broken):
        async def do_command(self, command, **kwargs):
            if self.failed == 3:  # back after all the tries of one stop
                self.broken = None
            return await super().do_command(command, **kwargs)

    run_expert(Recovers("stop_capture"), tmp_path, "--seeds", "0-1")
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [1]
    out = capsys.readouterr()
    assert WARNING not in out.out + out.err


@pytest.mark.parametrize("during", [False, True], ids=["before the stop", "during the failing stop"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_failing_controller_stop_does_not_lose_the_signal(tmp_path, monkeypatch, signals, capsys, sig, during):
    class Unstoppable(FakeController):
        async def do_command(self, command, **kwargs):
            if command["command"] == "stop" and self.starts:
                self.commands.append((self.cell.clock.time(), dict(command)))
                if during:
                    await deliver(sig)
                raise RuntimeError("stop dropped")
            return await super().do_command(command, **kwargs)

    async def signalled(c):
        await deliver(sig)

    cell = Cell()
    (colour,), _, _ = evaluate.episode_spec(10000, "seen", 1)
    script = carry(colour) if during else [idle, signalled]
    controller = cell.resources["ctl"] = Unstoppable(cell, script)
    with pytest.raises(BaseException) as stopped:
        run_main(evaluate, cell, tmp_path, monkeypatch, "--controller", "ctl", "--condition", "seen",
                 "--blocks", "1")
    assert stopped.type is (KeyboardInterrupt if sig == signal.SIGINT else SystemExit)
    assert len(controller.sent("start")) == 1 and controller.commands[-1][1]["command"] == "stop"
    assert not list(tmp_path.glob("*.jsonl")) and cell.closed_robot and not signals
    assert "CONTROLLER MAY STILL BE DRIVING" in capsys.readouterr().out


def test_a_hangup_ignored_by_nohup_stays_ignored(tmp_path, monkeypatch, signals):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    cell = Signalled({"teleop_move": signal.SIGHUP})
    run_main(expert, cell, tmp_path, monkeypatch, "--seeds", "0")
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [0]


@pytest.mark.parametrize("seeds", ["5000", "4990-5000", "6019", "10049", "0-20000"])
def test_capture_refuses_probe_baseline_and_evaluation_seeds(seeds):
    with pytest.raises(SystemExit):
        expert_args("--seeds", seeds)
    assert expert_args("--seeds", seeds, "--no-capture").seeds == seeds


def test_capture_refuses_held_out_orders():
    with pytest.raises(SystemExit):
        expert_args("--seeds", "0", "--condition", "held_out")
    assert expert_args("--seeds", "0", "--condition", "held_out", "--no-capture").no_capture


def test_per_order_stops_each_order_and_counts_earlier_rows(tmp_path, capsys):
    orders = blocks.orders_for("seen", 1)
    out = tmp_path / "episodes.jsonl"
    earlier = {"seed": 100, "order": list(orders[0]), "success": True, "varied": True}
    failed = {"seed": 101, "order": list(orders[1]), "success": False}
    out.write_text(json.dumps(earlier) + "\n" + json.dumps(failed) + "\n")
    run_expert(Cell(), tmp_path, "--seeds", "0-14", "--blocks", "1", "--per-order", "2")
    new = lines(out)[2:]
    assert Counter(tuple(r["order"]) for r in new) == {orders[0]: 1, orders[1]: 2, orders[2]: 2}
    assert f"recorded per order: {orders[0][0]} 2, {orders[1][0]} 2, {orders[2][0]} 2" in capsys.readouterr().out


def test_a_recorded_seed_is_not_recorded_again(tmp_path):
    run_expert(Cell(), tmp_path, "--seeds", "0-1")
    run_expert(Cell(), tmp_path, "--seeds", "0-2")
    assert [r["seed"] for r in lines(tmp_path / "episodes.jsonl")] == [0, 1, 2]


def test_the_ceiling_run_captures_nothing_and_keeps_to_its_own_file(tmp_path):
    cell = Cell()
    run_expert(cell, tmp_path, "--seeds", "10000-10001", "--no-capture", "--condition", "held_out")
    run_expert(cell, tmp_path, "--seeds", "10000-10001", "--no-capture", "--condition", "held_out")
    assert not (tmp_path / "episodes.jsonl").exists()
    assert not any(c[0] == "start_capture" for c in cell.log)
    rows = lines(tmp_path / "ceiling.jsonl")
    assert [r["seed"] for r in rows] == [10000, 10001]
    held = blocks.orders_for("held_out")
    for r in rows:
        assert (r["controller"], r["condition"], r["sequence_window"]) == ("expert", "held_out", None)
        assert tuple(r["order"]) == blocks.order_for(r["seed"], held)
        assert r["blocks"] == len(r["order"]) and r["success"]


def sent_pose(command):
    pose = json.loads(command["teleop_move"])["pose"]
    return [pose.get(k, 0.0) for k in "xyz"], pose.get("theta", 0.0)


def away_seed():
    """A seed whose recorded episode starts away from home."""
    return next(s for s in range(100) if blocks.plan(
        blocks.order_for(s, blocks.TRAIN_ORDERS), s, HOME, varied=True)[0].knots[0][1] != HOME)


def test_each_recorded_row_says_when_the_arm_was_pushed(tmp_path):
    def planned(seed):
        return blocks.plan(blocks.order_for(seed, blocks.TRAIN_ORDERS), seed, HOME, varied=True)[0]

    bumped = next(s for s in range(100) if len(planned(s).bumps) >= 2)
    straight = next(s for s in range(100) if not planned(s).bumps)
    cell = Cell()
    cell.move_takes = lambda n: 0.35 if n % 7 == 0 else 0.0  # so wall times are not the planned ones
    run_expert(cell, tmp_path, "--seeds", str(bumped))
    began = next(i for i, c in enumerate(cell.log) if c[0] == "start_capture")
    sent = [t for verb, t, _ in cell.log[began:] if verb == "teleop_move"]
    run_expert(cell, tmp_path, "--seeds", str(straight))
    first, second = lines(tmp_path / "episodes.jsonl")
    assert first["bumps"] == [[sent[round(a * 10)], sent[round(b * 10)]] for a, b in planned(bumped).bumps]
    assert second["bumps"] == []


@pytest.mark.parametrize("old", [{}, {"varied": False}])
def test_capture_refuses_a_file_with_demos_from_before_the_variation(tmp_path, old):
    out = tmp_path / "episodes.jsonl"
    out.write_text(json.dumps({"seed": 100, "order": ["red"], "success": True, **old}) + "\n")
    cell = Cell()
    with pytest.raises(SystemExit) as stopped:
        run_expert(cell, tmp_path, "--seeds", "0")
    assert str(out) in str(stopped.value) and "varied" in str(stopped.value)
    assert [c[0] for c in cell.log] == ["stop_capture"]  # one left on is still stopped; nothing moves
    assert len(lines(out)) == 1


def test_old_failures_and_runs_that_record_nothing_are_not_refused(tmp_path):
    out = tmp_path / "episodes.jsonl"
    out.write_text(json.dumps({"seed": 100, "order": ["red"], "success": False}) + "\n")
    run_expert(Cell(), tmp_path, "--seeds", "0")
    assert [r["seed"] for r in lines(out)] == [100, 0]
    out.write_text(json.dumps({"seed": 100, "order": ["red"], "success": True}) + "\n")
    run_expert(Cell(), tmp_path, "--seeds", "10000", "--no-capture")
    (row,) = lines(tmp_path / "ceiling.jsonl")
    assert "bumps" not in row


def test_the_arm_is_at_the_start_and_at_rest_before_capture_and_the_run_there_is_not_recorded(tmp_path):
    seed = away_seed()
    cell = Cell()
    run_expert(cell, tmp_path, "--seeds", str(seed))
    (row,) = lines(tmp_path / "episodes.jsonl")
    track, _ = blocks.plan(blocks.order_for(seed, blocks.TRAIN_ORDERS), seed, HOME, varied=True)
    _, start, yaw, _ = track.knots[0]
    began = next(i for i, c in enumerate(cell.log) if c[0] == "start_capture")
    there = [c for c in cell.log[:began] if c[0] == "teleop_move"]
    points = [sent_pose(c[2])[0] for c in there]
    assert points[0] == pytest.approx(list(HOME)) and points[-1] == pytest.approx(list(start))
    # 0.5 s held: the last point is sent again and again, then capture starts
    assert blocks.START_HOLD_S == 0.5
    arrived = next(i for i, p in enumerate(points) if p == pytest.approx(list(start)))
    assert cell.log[began][1] - there[arrived][1] >= blocks.START_HOLD_S
    assert all(p == pytest.approx(list(start)) for p in points[arrived:])
    assert sent_pose(there[-1][2])[1] == pytest.approx((180 - yaw) % 360)
    # straight, at the normal speed, 10 Hz, never low
    for a, b in itertools.pairwise(points):
        assert math.dist(a, b) <= blocks.SPEED_MM_S / 10 + 1e-6 and b[2] >= blocks.LOW_MM
        assert math.dist(HOME, b) + math.dist(b, start) == pytest.approx(math.dist(HOME, start))
    assert all(b[1] - a[1] == pytest.approx(0.1, abs=1e-5) for a, b in itertools.pairwise(there))
    recorded = [c for c in cell.log[began:] if c[0] == "teleop_move"]
    assert sent_pose(recorded[0][2])[0] == pytest.approx(list(start))
    assert len(recorded) == round(track.t * 10) + 1 + expert.TAIL_TICKS
    assert [c[0] for c in cell.log].count("teleop_start") == 1
    window = row["sequence_window"]
    assert window[0] == cell.log[began][1] == min(s["start"] for s in row["spans"])
    assert row["seconds"] == round(window[1] - window[0], 1) < track.t + 1
    assert row["varied"] is True and row["success"] is True


@pytest.mark.parametrize("flags", [["--no-capture"], ["--probe", "pol"]])
def test_runs_that_record_nothing_use_the_unvaried_plan(tmp_path, flags):
    seed = away_seed()
    cell = Cell()
    cell.resources["pol"] = FakePolicy(cell)
    run_expert(cell, tmp_path, "--seeds", str(seed), *flags)
    (row,) = lines(tmp_path / ("probe.jsonl" if "--probe" in flags else "ceiling.jsonl"))
    track, _ = blocks.plan(blocks.order_for(seed, blocks.TRAIN_ORDERS), seed, HOME)
    moves = [c for c in cell.log if c[0] == "teleop_move"]
    assert len(moves) == round(track.t * 10) + 1 + expert.TAIL_TICKS
    for tick, move in enumerate(moves):
        assert sent_pose(move[2])[0] == pytest.approx(list(track.sample(tick / 10)[0]))
    assert row["planned_s"] == track.t and row["varied"] is False


def test_a_failure_on_the_way_to_the_start_stops_teleop_and_records_nothing(tmp_path, capsys):
    cell = Cell()
    cell.fail_move_at = 5
    run_expert(cell, tmp_path, "--seeds", str(away_seed()))
    assert [c[0] for c in cell.log][-2:] == ["stop_capture", "teleop_stop"]
    assert not capturing(cell) and not (tmp_path / "episodes.jsonl").exists()
    assert "teleop fell over" in capsys.readouterr().out


def test_a_signal_on_the_way_to_the_start_stops_teleop_without_capturing(tmp_path, monkeypatch, signals):
    class Early(Cell):
        sig = signal.SIGTERM

        async def do_command(self, command, **kwargs):
            if "teleop_move" in command and self.sig and self.moves == 3:
                sig, self.sig = self.sig, None
                await deliver(sig)
            return await super().do_command(command, **kwargs)

    cell = Early()
    with pytest.raises(SystemExit, match="stopped by SIGTERM"):
        run_main(expert, cell, tmp_path, monkeypatch, "--seeds", f"{away_seed()}-{away_seed() + 3}")
    assert [c[0] for c in cell.log][-2:] == ["stop_capture", "teleop_stop"]
    assert cell.moves == 3 and not capturing(cell)
    assert not (tmp_path / "episodes.jsonl").exists() and cell.closed_robot and not signals


class FakePolicy:
    def __init__(self, cell, size=(224, 224), reply=lambda n: "Pick up the red block."):
        self.cell, self.asked = cell, []
        self.size, self.reply = size, reply

    async def do_command(self, command, **kwargs):
        if command["command"] == "specs":
            return {"image_feature_keys": ["observation.images.scene_cam", "observation.images.wrist_cam"],
                    "preprocess_image_size": list(self.size), "input_features": {}}
        self.asked.append((self.cell.clock.time(), command))
        said = self.reply(len(self.asked))
        if isinstance(said, Exception):
            raise said
        return {"text": said}


def test_the_probe_asks_once_a_second_and_compares_with_the_current_label(tmp_path):
    cell = Cell()
    policy = cell.resources["pol"] = FakePolicy(cell)
    run_expert(cell, tmp_path, "--seeds", "5000", "--probe", "pol")
    assert not any(c[0] == "start_capture" for c in cell.log)
    (row,) = lines(tmp_path / "probe.jsonl")
    assert row["policy"] == "pol"
    samples = row["samples"]
    order = blocks.order_for(5000, blocks.TRAIN_ORDERS)
    track, spans = blocks.plan(order, 5000, HOME)  # a probe is never varied
    assert len(samples) == int(track.t) + 1 == len(policy.asked)
    subtasks = [s for s in spans if s.kind == "subtask"]
    for i, sample in enumerate(samples):
        label = next((s.text for s in subtasks if s.start_s <= i < s.end_s), subtasks[-1].text)
        assert sample["label"] == label and sample["said"] == "Pick up the red block."
        assert sample["match"] == (label == "pick up the red block")
    command = policy.asked[0][1]
    assert command["command"] == "next_subtask" and command["goal"] == blocks.task_text(order)
    assert set(command["images"]) == {"observation.images.scene_cam", "observation.images.wrist_cam"}
    image = command["images"]["observation.images.scene_cam"]
    assert (image["height"], image["width"], image["encoding"]) == (224, 224, "jpeg")
    assert command["state"]["values"] == [0.0, -90.0, 90.0, -90.0, -90.0, 0.0, 0.0]  # the gripper: 0 = open


def probe(tmp_path, seeds, grip_slips=False, **policy):
    cell = Cell()
    cell.grip_slips = grip_slips
    fake = cell.resources["pol"] = FakePolicy(cell, **policy)
    run_expert(cell, tmp_path, "--seeds", seeds, "--probe", "pol")
    return fake


def score_line(capsys):
    return next(line for line in capsys.readouterr().out.splitlines() if line.startswith("pol:"))


def test_the_probe_leaves_out_episodes_the_expert_failed(tmp_path, capsys):
    probe(tmp_path, "5000", grip_slips=True)
    assert lines(tmp_path / "probe.jsonl")[0]["success"] is False
    assert score_line(capsys).startswith("pol: 0/0 subtasks matched")
    probe(tmp_path, "5001")
    (_, good) = lines(tmp_path / "probe.jsonl")
    matched = sum(s["match"] for s in good["samples"])
    line = score_line(capsys)
    assert line.startswith(f"pol: {matched}/{len(good['samples'])} ") and "1 seed(s) left out" in line


def test_an_empty_subtask_is_a_miss_and_other_errors_are_counted_apart(tmp_path, capsys):
    def reply(n):
        if n == 1:
            return RuntimeError("the policy generated an empty subtask")
        return RuntimeError("socket closed") if n == 2 else "nonsense"

    fake = probe(tmp_path, "5000", reply=reply)
    line = score_line(capsys)
    assert line.startswith(f"pol: 0/{len(fake.asked) - 1} ") and "1 sample(s) lost to other errors" in line


def test_the_probe_total_is_the_files_and_a_done_seed_is_not_repeated(tmp_path, capsys):
    first = probe(tmp_path, "5000")
    capsys.readouterr()
    second = probe(tmp_path, "5000-5001")
    rows = lines(tmp_path / "probe.jsonl")
    assert [r["seed"] for r in rows] == [5000, 5001]
    samples = [s for r in rows for s in r["samples"]]
    assert len(samples) == len(first.asked) + len(second.asked)
    assert score_line(capsys).startswith(f"pol: {sum(s['match'] for s in samples)}/{len(samples)} ")


def test_probe_images_are_resized_as_the_controller_does_it(tmp_path):
    # stripes 4 px wide each: a 4x bilinear downscale without antialiasing samples only the white middle
    stripes = np.tile(np.array([0, 255, 255, 0], dtype=np.uint8), (480, 160))
    cell = Cell()
    cell.image = Image.fromarray(np.dstack([stripes] * 3))
    fake = cell.resources["pol"] = FakePolicy(cell, size=(160, 160))  # 640x480 -> 120x160, black above
    run_expert(cell, tmp_path, "--seeds", "5000", "--probe", "pol")
    sent = fake.asked[0][1]["images"]["observation.images.scene_cam"]
    got = np.asarray(Image.open(io.BytesIO(base64.b64decode(sent["data"]))))
    assert got.shape == (160, 160, 3)
    assert got[:36].max() < 10 and got[44:].min() > 245


def test_keys_come_from_the_environment_and_never_reach_an_error(monkeypatch):
    for name, value in (("VIAM_ADDRESS", "host.example"), ("VIAM_API_KEY_ID", "kid"), ("VIAM_API_KEY", "s3cret")):
        monkeypatch.setenv(name, value)
    args = expert.parse_args(["--seeds", "0"])
    assert (args.address, args.key_id, args.key) == ("host.example", "kid", "s3cret")
    assert expert.b.scrub(RuntimeError("s3cret kid at host.example"), args) == (
        "RuntimeError: <redacted> <redacted> at <redacted>")


def test_a_malformed_key_id_is_not_printed():
    args = expert.parse_args(["host.example", "not-a-uuid", "s3cret", "--seeds", "0"])
    with pytest.raises(SystemExit) as stopped:
        asyncio.run(expert.b.connect(args))
    message = str(stopped.value)
    assert "could not connect" in message and "not-a-uuid" not in message and "s3cret" not in message


# -- release and scoring --------------------------------------------------------------


def see(referee, *samples):
    for positions, holding in samples:
        referee.see(positions, holding)


def red_at(position):
    return {"red": position, "green": on_table(), "blue": on_table()}


def test_a_block_held_in_the_bin_does_not_count():
    referee = blocks.Referee(("red",))
    see(referee, (red_at(on_table()), False), (red_at(on_table()), True), (red_at(in_bin()), True),
        (red_at(in_bin()), True), (red_at(on_table()), True), (red_at(on_table()), False),
        (red_at(on_table()), False))
    assert (referee.score.success, referee.score.correct, referee.score.failed) == (False, 0, False)


def test_a_released_block_counts_and_one_dropped_grasp_reading_does_not():
    referee = blocks.Referee(("red",))
    see(referee, (red_at(in_bin()), True), (red_at(in_bin()), False), (red_at(in_bin()), True))
    assert referee.score.correct == 0
    see(referee, (red_at(in_bin()), False), (red_at(in_bin()), False))
    assert referee.score.success


def test_the_referee_says_which_block_was_lifted_first():
    referee = blocks.Referee(("blue",))
    lifted = {"red": on_table(), "green": [0.45, 0.0, 0.2], "blue": on_table()}
    see(referee, ({c: on_table() for c in blocks.COLOURS}, True), (lifted, True))
    see(referee, ({"red": [0.45, 0.0, 0.2], "green": on_table(), "blue": on_table()}, True))
    assert referee.picked == "green"


def test_of_two_blocks_up_the_one_at_the_tool_was_picked():
    referee = blocks.Referee(("blue",))
    both = {"red": [0.45, 0.0, 0.2], "green": [0.5, 0.0, 0.2], "blue": on_table()}
    referee.see(both, True, (501.0, 0.0, 200.0))
    assert referee.picked == "green"


# -- eval.py --------------------------------------------------------------------------


def test_orders_are_balanced_and_shared_between_expert_and_eval():
    for condition, n in itertools.product(("seen", "wording", "held_out", "steer"), (None, 1, 2, 3)):
        if (condition == "held_out" and n == 1) or (condition == "steer" and n in (2, 3)):
            with pytest.raises(ValueError):
                blocks.orders_for(condition, n)
            continue
        orders = blocks.orders_for(condition, n)
        counts = Counter(evaluate.episode_spec(seed, condition, n)[0] for seed in blocks.seeds(blocks.EVAL_SEEDS))
        assert set(counts) == set(orders) and max(counts.values()) - min(counts.values()) <= 1
        ceiling = "held_out" if condition == "held_out" else "seen"
        expert_orders = blocks.orders_for(ceiling, 1 if condition == "steer" else n)
        for seed in blocks.seeds(blocks.EVAL_SEEDS):
            assert evaluate.episode_spec(seed, condition, n)[0] == blocks.order_for(seed, expert_orders)


def test_the_condition_picks_the_orders_and_the_wording():
    assert set(blocks.orders_for("held_out")) == blocks.HELD_OUT
    assert blocks.orders_for("held_out") == [o for o in blocks.ORDERS if o in blocks.HELD_OUT]  # not set order
    assert blocks.orders_for("seen") == blocks.orders_for("wording") == blocks.TRAIN_ORDERS
    used = set()
    for seed in range(110):
        for condition in ("seen", "held_out"):
            order, task, first = evaluate.episode_spec(seed, condition, None)
            assert task == first == blocks.task_text(order)
        order, task, first = evaluate.episode_spec(seed, "wording", None)
        assert task == first and task in wordings.held_out_wordings(order)
        used.add((order, task))
        order, task, first = evaluate.episode_spec(seed, "steer", None)
        assert len(order) == 1 and task == blocks.task_text(order)
        assert first in [blocks.task_text((c,)) for c in blocks.COLOURS if c != order[0]]
    assert len(used) == 55  # every order meets every held-out wording


class FakeController:
    """Each status call after `start` plays the next step of a script on the cell."""

    def __init__(self, cell, script=(), states=()):
        self.cell, self.script_for = cell, script
        self.states = states  # status states before "running"
        self.commands = []
        self.fail_start = ()  # start call numbers that raise
        self.fail_stop = False
        self.error_text = "boom at addr"
        self.instruction_fails = None  # the state status reports once set_instruction has failed
        self.on_stop = None
        self.telemetry = []  # more status keys, one dict per status call
        self.starts = 0

    async def do_command(self, command, **kwargs):
        self.commands.append((self.cell.clock.time(), dict(command)))
        verb = command["command"]
        if verb == "start":
            self.starts += 1
            if self.starts in self.fail_start:
                raise RuntimeError("no such service at addr")
            self.steps = iter(self.script_for(command["task"]) if callable(self.script_for) else self.script_for)
            self.pending = list(self.states)
        if verb == "stop" and self.starts and self.fail_stop:
            raise RuntimeError("stop timed out")
        if verb == "stop" and self.starts and self.on_stop:
            await self.on_stop(self.cell)
        if verb == "set_instruction" and self.instruction_fails:
            self.pending = [self.instruction_fails] * 10_000
            raise RuntimeError("set_instruction: nothing is running")
        if verb != "status":
            return {"ok": True}
        if self.pending:
            state = self.pending.pop(0)
        else:
            step = next(self.steps, None)
            state = (await step(self.cell)) if step else None
            state = state or "running"
        more = self.telemetry.pop(0) if self.telemetry else {}
        return {"state": state, "last_error": self.error_text if state == "error" else "", "subtask_failures": 0} | more

    def sent(self, verb):
        return [(t, c) for t, c in self.commands if c["command"] == verb]


def toward(colour, dz=30.0):
    async def step(cell):
        x, y, z = (v * 1000 for v in cell.positions[colour])
        cell.move_tool((x, y, z + 5))

    return step


async def grab(cell):
    await cell.grab()


async def release(cell):
    await cell.open()


async def over_bin(cell):
    cell.move_tool((*blocks.BIN_MM, 200.0))


async def dip(cell):
    cell.move_tool((*blocks.BIN_MM, 40.0))


async def idle(cell):
    pass


async def error(cell):
    return "error"


def carry(colour):
    return [toward(colour), grab, over_bin, release, idle, idle]


def evaluate_one(script, seed=0, condition="seen", n=1, cell=None, self_driven=False, states=(), **controller_is):
    cell = cell or Cell()
    controller = cell.resources["ctl"] = FakeController(cell, script, states)
    vars(controller).update(controller_is)
    args = SimpleNamespace(address="addr", key_id="kid", key="sekrit")
    row = asyncio.run(evaluate.episode(cell, "ctl", seed, condition, n, self_driven, cell.clock, args))
    return row, controller


def test_eval_scores_a_good_run_and_always_stops():
    order, task, _ = evaluate.episode_spec(2, "seen", 2)
    row, controller = evaluate_one([s for c in order for s in carry(c)], seed=2, n=2)
    assert (row["success"], row["correct"], row["ended"], row["error"]) == (True, 2, "success", "")
    assert (row["controller"], row["condition"], row["blocks"], row["seed"], row["task"]) == ("ctl", "seen", 2, 2, task)
    assert row["order"] == list(order) and row["self_driven"] is False
    verbs = [c["command"] for _, c in controller.commands]
    assert verbs[-1] == "stop" and controller.sent("start")[0][1] == {"command": "start", "task": task}


def test_a_policy_that_dips_a_block_in_the_bin_and_lifts_it_out_does_not_score():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)
    row, _ = evaluate_one([toward(colour), grab, over_bin, dip, idle, idle, over_bin, toward(colour), idle])
    assert (row["success"], row["correct"], row["ended"]) == (False, 0, "timeout")


def test_eval_ends_at_the_first_mistake():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)
    wrong = next(c for c in blocks.COLOURS if c != colour)
    row, _ = evaluate_one([*carry(wrong), *carry(colour)])
    assert (row["success"], row["correct"], row["ended"]) == (False, 0, "mistake")
    assert row["seconds"] < 2


@pytest.mark.parametrize("n", [1, 3])
def test_the_time_limit_grows_with_the_blocks_and_counts_from_running(n):
    row, controller = evaluate_one([], n=n, states=["waiting_for_policy"] * 400)
    assert (row["success"], row["ended"], row["error"]) == (False, "timeout", "")
    assert row["seconds"] == pytest.approx(30 * n, abs=0.5)
    assert controller.sent("stop")[-1][0] - controller.sent("start")[0][0] > 40 + 30 * n - 1


def test_a_controller_error_is_the_runs_outcome_only_once_it_was_running():
    row, _ = evaluate_one([idle, error])
    assert (row["ended"], row["error"], row["success"]) == ("controller_error", "", False)
    assert row["last_error"] == "boom at <redacted>"
    row, controller = evaluate_one([], states=["waiting_for_policy", "error"])
    assert row["ended"] == "error" and row["error"] == "controller never ran: boom at <redacted>"
    assert controller.commands[-1][1]["command"] == "stop"


def test_a_policy_that_never_gets_ready_is_an_error():
    row, controller = evaluate_one([], states=["waiting_for_policy"] * 10_000)
    assert row["ended"] == "error" and "not running" in row["error"]
    assert controller.commands[-1][1]["command"] == "stop"


@pytest.mark.parametrize("why", [
    "first subtask prediction failed: the policy generated an empty subtask",
    "first subtask prediction failed: next_subtask returned an empty or non-string text: ''",
])
def test_an_empty_first_subtask_is_a_scored_failure(why):
    row, _ = evaluate_one([], self_driven=True, states=["waiting_for_policy", "error"], error_text=why)
    assert (row["ended"], row["error"], row["success"]) == ("no_subtask", "", False)


@pytest.mark.parametrize("why", [
    "first subtask prediction failed: next_subtask did not return within 30s",
    "self_driven: the policy cannot generate subtasks",
    "policy failed to load",
])
def test_other_failures_before_running_stay_errors(why):
    row, _ = evaluate_one([], self_driven=True, states=["error"], error_text=why)
    assert row["ended"] == "error" and why in row["error"]


def test_a_block_that_lands_just_after_the_limit_ends_the_run_as_a_success():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)

    async def let_go(cell):
        await cell.open()

    row, _ = evaluate_one([toward(colour), grab, over_bin], on_stop=let_go)
    assert (row["success"], row["ended"]) == (True, "success") and row["seconds"] >= 30


def test_a_block_that_bounces_out_after_the_stop_has_its_own_ending():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)

    async def bounce(cell):
        cell.positions[colour] = on_table()

    row, _ = evaluate_one(carry(colour), on_stop=bounce)
    assert (row["success"], row["ended"], row["error"]) == (False, "bounced_out", "")


def test_a_wrong_block_that_falls_in_after_the_stop_is_a_mistake():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)
    other = next(c for c in blocks.COLOURS if c != colour)

    async def drop_another(cell):
        cell.positions[other] = in_bin()

    row, _ = evaluate_one(carry(colour), on_stop=drop_another)
    assert (row["success"], row["ended"]) == (False, "mistake")


def status_keys(regime, starved):
    return {"regime": regime, "starved_ticks": float(starved)}  # protobuf numbers are floats


def test_eval_records_how_often_the_controller_was_sequential_and_its_starved_ticks():
    running = ["overlap", "sequential", "sequential", "overlap", "sequential", "sequential", "overlap", "overlap",
               "overlap"]
    telemetry = [status_keys("sequential", 0)] * 2  # before running: not a poll of the run
    telemetry += [status_keys(regime, i) for i, regime in enumerate(running)]
    telemetry += [status_keys("sequential", 9)]  # the poll that finds the error: its count stands, not its regime
    row, _ = evaluate_one([idle] * 9 + [error], states=["waiting_for_policy"] * 2, telemetry=telemetry)
    assert (row["sequential_seen"], row["sequential_fraction"]) == (True, pytest.approx(4 / 9, abs=1e-3))
    assert row["starved_ticks"] == 9 and isinstance(row["starved_ticks"], int)
    row, _ = evaluate_one([idle, error], telemetry=[status_keys("overlap", 0)] * 2)
    assert (row["sequential_seen"], row["sequential_fraction"], row["starved_ticks"]) == (False, 0.0, 0)


@pytest.mark.parametrize("states, telemetry", [
    ([], []),  # a controller that doesn't report them
    (["waiting_for_policy", "error"], [status_keys("", 0)] * 2),  # never ran
])
def test_telemetry_that_was_never_reported_is_unknown(states, telemetry):
    row, _ = evaluate_one([idle, error], states=states, telemetry=list(telemetry))
    assert (row["sequential_seen"], row["sequential_fraction"], row["starved_ticks"]) == (None, None, None)


def test_self_driven_is_passed_on():
    row, controller = evaluate_one([], self_driven=True, states=["error"])
    assert controller.sent("start")[0][1]["self_driven"] is True and row["self_driven"] is True


def steer_blocks(seed):
    """(the block steered to, the block named at the start)."""
    (target,), _, first = evaluate.episode_spec(seed, "steer", None)
    return target, next(c for c in blocks.COLOURS if blocks.task_text((c,)) == first)


def approach(colour, fraction, seen=None):
    """Above the point `fraction` of the way from home to the block."""

    async def step(cell):
        x, y = (v * 1000 for v in cell.positions[colour][:2])
        cell.move_tool((HOME[0] + fraction * (x - HOME[0]), HOME[1] + fraction * (y - HOME[1]), 300.0))
        if seen is not None:
            seen.append(cell.clock.time())

    return step


def lift(colour, at=None):
    async def close(cell):
        if at is not None:
            at.append(cell.clock.time())
        await cell.grab()

    return [toward(colour), close, over_bin]


@pytest.mark.parametrize("seed", range(6))
def test_steer_halfway_to_the_first_block_and_succeeds_on_lifting_the_new_one(seed):
    target, old = steer_blocks(seed)
    short, past, grabbed = [], [], []
    script = [idle, approach(old, 0.4, short), idle, approach(old, 0.6, past), idle, *lift(target, grabbed),
              *[idle] * 20]
    row, controller = evaluate_one(script, seed=seed, condition="steer", n=None)
    ((at, command),) = controller.sent("set_instruction")
    assert command == {"command": "set_instruction", "text": f"pick up the {target} block"}
    assert controller.sent("start")[0][1]["task"] == blocks.task_text((old,))
    assert short[0] < past[0] <= at < grabbed[0]
    assert (row["success"], row["steered"], row["picked"], row["ended"]) == (True, True, target, "success")
    assert row["seconds"] < 2  # it ends at the lift, with nothing binned
    assert (row["order"], row["task"], row["from_task"]) == (
        [target], blocks.task_text((target,)), blocks.task_text((old,)))


def test_lifting_another_block_first_ends_a_steering_run_as_a_mistake():
    target, old = steer_blocks(0)
    script = [approach(old, 0.6), idle, *lift(old), release, idle, *lift(target), release]
    row, _ = evaluate_one(script, condition="steer", n=None)
    assert (row["success"], row["picked"], row["ended"], row["error"]) == (False, old, "mistake", "")
    assert row["seconds"] < 1


def test_a_steering_run_that_never_gets_halfway_is_a_failure_of_its_own_kind():
    _, old = steer_blocks(0)
    row, controller = evaluate_one([approach(old, 0.4)], condition="steer", n=None)
    assert not controller.sent("set_instruction")
    assert (row["success"], row["steered"], row["ended"], row["error"]) == (False, False, "timeout_unsteered", "")


def test_a_controller_that_errs_as_it_gets_halfway_is_scored_not_steered():
    _, old = steer_blocks(0)

    async def move_and_fail(cell):
        await approach(old, 0.6)(cell)
        return "error"

    row, controller = evaluate_one([idle, move_and_fail], condition="steer", n=None)
    assert not controller.sent("set_instruction")
    assert (row["ended"], row["error"], row["success"]) == ("controller_error", "", False)


@pytest.mark.parametrize("state, ended", [("error", "controller_error"), ("running", "error")])
def test_a_refused_steering_instruction_is_scored_only_if_the_controller_has_errored(state, ended):
    _, old = steer_blocks(0)
    row, _ = evaluate_one([approach(old, 0.6)], condition="steer", n=None, instruction_fails=state)
    assert (row["ended"], row["steered"], row["success"]) == (ended, False, False)
    assert bool(row["error"]) == (state == "running")


def snatch(colour):
    """Grabbed and lifted before the tool is seen halfway."""

    async def grab_it(cell):
        cell.move_tool([v * 1000 for v in cell.positions[colour]])
        await cell.grab()

    return [grab_it, over_bin, release, idle, idle]


@pytest.mark.parametrize("which", ["the target", "a third block"])
def test_lifting_a_block_it_was_not_told_to_before_the_steering_is_a_failure_of_its_own_kind(which):
    target, old = steer_blocks(0)
    colour = target if which == "the target" else next(c for c in blocks.COLOURS if c not in (target, old))
    row, controller = evaluate_one(snatch(colour), condition="steer", n=None)
    assert not controller.sent("set_instruction")
    assert (row["success"], row["steered"], row["picked"], row["ended"], row["error"]) == (
        False, False, colour, "wrong_block_unsteered", "")


def test_lifting_the_named_block_before_the_steering_is_an_error_not_a_score():
    _, old = steer_blocks(0)
    row, controller = evaluate_one(snatch(old), condition="steer", n=None)
    assert not controller.sent("set_instruction")
    assert row["success"] is False and "before the steering" in row["error"]


def test_one_failed_run_does_not_stop_the_rest_and_only_errors_are_rerun(tmp_path):
    cell = Cell()
    controller = cell.resources["ctl"] = FakeController(cell)
    controller.fail_start = (2,)
    args = evaluate.parse_args(["addr", "kid", "sekrit", "--controller", "ctl", "--condition", "seen",
                                "--blocks", "1", "--seeds", "10000-10002"])
    asyncio.run(evaluate.run(cell, args, tmp_path, cell.clock))
    path = tmp_path / "eval-ctl-seen.jsonl"
    rows = lines(path)
    assert [(r["seed"], r["ended"]) for r in rows] == [(10000, "timeout"), (10001, "error"), (10002, "timeout")]
    assert rows[1]["error"] == "RuntimeError: no such service at <redacted>"
    assert len(controller.sent("stop")) >= 3
    assert "sekrit" not in path.read_text() and "addr" not in path.read_text()
    asyncio.run(evaluate.run(cell, args, tmp_path, cell.clock))
    assert [r["seed"] for r in lines(path)[3:]] == [10001]


def test_three_errored_seeds_in_a_row_stop_the_eval_and_a_rerun_resumes(tmp_path, capsys):
    cell = Cell()
    controller = cell.resources["ctl"] = FakeController(cell)
    controller.fail_start = (2, 3, 4)
    args = evaluate.parse_args(["addr", "kid", "sekrit", "--controller", "ctl", "--condition", "seen",
                                "--blocks", "1", "--seeds", "10000-10005"])
    with pytest.raises(SystemExit) as stopped:
        asyncio.run(evaluate.run(cell, args, tmp_path, cell.clock))
    message = str(stopped.value)
    assert "3 seeds in a row" in message and "no such service" in message and "addr" not in message
    path = tmp_path / "eval-ctl-seen.jsonl"
    assert [(r["seed"], bool(r["error"])) for r in lines(path)] == [
        (10000, False), (10001, True), (10002, True), (10003, True)]
    asyncio.run(evaluate.run(cell, args, tmp_path, cell.clock))
    assert [r["seed"] for r in lines(path)[4:]] == [10001, 10002, 10003, 10004, 10005]


def test_errors_apart_do_not_stop_the_eval(tmp_path):
    cell = Cell()
    controller = cell.resources["ctl"] = FakeController(cell)
    controller.fail_start = (1, 2, 4, 5)
    args = evaluate.parse_args(["addr", "kid", "sekrit", "--controller", "ctl", "--condition", "seen",
                                "--blocks", "1", "--seeds", "10000-10005"])
    asyncio.run(evaluate.run(cell, args, tmp_path, cell.clock))
    assert len(lines(tmp_path / "eval-ctl-seen.jsonl")) == 6


def test_a_run_that_could_not_be_stopped_is_an_error():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)
    cell = Cell()
    controller = cell.resources["ctl"] = FakeController(cell, carry(colour))
    controller.fail_stop = True
    args = SimpleNamespace(address="addr", key_id="kid", key="sekrit")
    row = asyncio.run(evaluate.episode(cell, "ctl", 0, "seen", 1, False, cell.clock, args))
    assert row["success"] is False and row["error"] == "stop failed: RuntimeError: stop timed out"


def test_eval_arguments():
    args = evaluate.parse_args(["a", "i", "k", "--controller", "c", "--condition", "steer"])
    assert args.seeds == blocks.EVAL_SEEDS and args.self_driven is False
    for bad in (["--condition", "held_out", "--blocks", "1"], ["--condition", "steer", "--blocks", "2"]):
        with pytest.raises(SystemExit):
            evaluate.parse_args(["a", "i", "k", "--controller", "c", *bad])


# -- eval.py, one step at a time -------------------------------------------------------


def commanded(colour):
    return {"command": "set_instruction", "text": f"put the {colour} block in the bin"}


def marked(times, step, cell_clock):
    async def run(cell):
        times.append(cell_clock.time())
        return await step(cell)

    return run


def test_steps_has_the_orders_and_layouts_of_seen_and_wording():
    for n in (None, 1, 2, 3):
        for seed in range(10000, 10050):
            order, task, first = evaluate.episode_spec(seed, "steps", n)
            assert order == evaluate.episode_spec(seed, "seen", n)[0] == evaluate.episode_spec(seed, "wording", n)[0]
            assert task == blocks.task_text(order) and first == blocks.task_text(order[:1])
    args = evaluate.parse_args(["a", "i", "k", "--controller", "c", "--condition", "steps", "--blocks", "3"])
    assert args.condition == "steps"


@pytest.mark.parametrize("seed", [3, 9])  # two and three blocks
def test_steps_sends_each_next_block_once_after_the_last_has_landed(seed):
    order, task, first = evaluate.episode_spec(seed, "steps", None)
    assert len(order) > 1
    row, controller = evaluate_one([s for c in order for s in [*carry(c), idle, idle]], seed=seed,
                                   condition="steps", n=None)
    assert controller.sent("start")[0][1] == {"command": "start", "task": first}
    assert [c for _, c in controller.sent("set_instruction")] == [commanded(c) for c in order[1:]]
    assert (row["success"], row["correct"], row["ended"], row["error"]) == (True, len(order), "success", "")
    assert row["task"] == task and row["order"] == list(order)
    assert [c["text"] for c in row["commands"]] == [blocks.task_text((c,)) for c in order[1:]]
    started = controller.sent("status")[0][0]
    for record, (at, _) in zip(row["commands"], controller.sent("set_instruction")):
        assert record["seconds"] == pytest.approx(at - started, abs=0.05)
        assert record["since_landed_s"] == pytest.approx(0.1, abs=0.01)  # the second reading in a row


def test_steps_sends_nothing_while_the_block_is_held_over_or_in_the_bin():
    order, _, _ = evaluate.episode_spec(2, "steps", 2)
    cell, released = Cell(), []
    script = [toward(order[0]), grab, over_bin, dip, idle, idle, marked(released, release, cell.clock), idle, idle]
    _, controller = evaluate_one(script, seed=2, condition="steps", n=2, cell=cell)
    ((at, command),) = controller.sent("set_instruction")
    assert command == commanded(order[1]) and at > released[0]


def test_a_wrong_block_is_a_mistake_in_steps_too():
    order, _, _ = evaluate.episode_spec(2, "steps", 2)
    wrong = next(c for c in blocks.COLOURS if c != order[0])
    row, controller = evaluate_one(carry(wrong), seed=2, condition="steps", n=2)
    assert not controller.sent("set_instruction")
    assert (row["success"], row["ended"], row["correct"], row["commands"]) == (False, "mistake", 0, [])


def test_two_blocks_landing_at_once_end_a_steps_run_with_nothing_sent():
    order, _, _ = evaluate.episode_spec(2, "steps", 2)

    async def both(cell):
        for colour in order:
            cell.positions[colour] = in_bin()

    row, controller = evaluate_one([both, idle, idle], seed=2, condition="steps", n=2)
    assert not controller.sent("set_instruction") and row["ended"] == "mistake"


def test_the_time_limit_of_a_steps_run_is_the_whole_tasks():
    order, _, _ = evaluate.episode_spec(2, "steps", 2)
    row, controller = evaluate_one(carry(order[0]), seed=2, condition="steps", n=2)
    assert len(controller.sent("set_instruction")) == 1
    assert (row["success"], row["correct"], row["ended"], row["error"]) == (False, 1, "timeout", "")
    assert row["seconds"] == pytest.approx(60, abs=0.5)


@pytest.mark.parametrize("state, ended", [("error", "controller_error"), ("running", "error")])
def test_a_refused_next_step_is_scored_only_if_the_controller_has_errored(state, ended):
    order, _, _ = evaluate.episode_spec(2, "steps", 2)
    row, controller = evaluate_one(carry(order[0]), seed=2, condition="steps", n=2, instruction_fails=state)
    assert len(controller.sent("set_instruction")) == 1
    assert (row["ended"], row["success"], row["commands"]) == (ended, False, [])
    assert bool(row["error"]) == (state == "running")


def test_a_rerun_of_steps_skips_the_finished_seeds(tmp_path):
    cell = Cell()
    cell.resources["ctl"] = FakeController(cell)
    args = evaluate.parse_args(["addr", "kid", "sekrit", "--controller", "ctl", "--condition", "steps",
                                "--blocks", "2", "--seeds", "10000-10002"])
    for _ in range(2):
        asyncio.run(evaluate.run(cell, args, tmp_path, cell.clock))
    assert [r["seed"] for r in lines(tmp_path / "eval-ctl-steps.jsonl")] == [10000, 10001, 10002]


def test_steps_refuses_self_driven(capsys):
    with pytest.raises(SystemExit):
        evaluate.parse_args(["a", "i", "k", "--controller", "c", "--condition", "steps", "--self-driven"])
    error = capsys.readouterr().err
    assert "--self-driven" in error and "steps" in error and "set_instruction" in error


# -- eval.py, picks and an empty closed gripper -----------------------------------------


@pytest.mark.parametrize("condition", ["seen", "wording", "held_out", "steps"])
def test_every_lift_is_recorded_with_its_time(condition):
    order, _, _ = evaluate.episode_spec(2, condition, 2)
    cell, lifted = Cell(), []
    wrong = next(c for c in blocks.COLOURS if c not in order)
    # a block lifted and put back on the table, then the task done
    script = [toward(wrong), grab, marked(lifted, approach(wrong, 1.0), cell.clock), release, idle, idle]
    for colour in order:
        script += [toward(colour), grab, marked(lifted, over_bin, cell.clock), release, idle, idle]
    row, controller = evaluate_one(script, seed=2, condition=condition, n=2, cell=cell)
    assert row["success"] and [p["colour"] for p in row["picks"]] == [wrong, *order]
    started = controller.sent("status")[0][0]
    assert [p["seconds"] for p in row["picks"]] == pytest.approx([t - started for t in lifted], abs=0.05)
    assert row["empty_closed_s"] == 0.0
    # what was next to go in at each lift
    assert [p["wanted"] for p in row["picks"]] == [order[0], *order]


def test_one_dropped_grasp_reading_is_not_a_second_lift_and_a_binned_block_below_is_not_one():
    referee = blocks.Referee(("blue",))
    stacked = [0.5, 0.3, 0.08]  # on another block in the bin: as high as a lifted one
    up = [0.45, 0.0, 0.2]
    before = {"red": stacked, "green": on_table(), "blue": on_table()}
    carried = before | {"green": up}
    see(referee, (before, False), (before, False), (before, True), (carried, True), (carried, False),
        (carried, True))
    assert referee.lifts == ["green"]


def test_the_time_closed_on_nothing_is_added_up_without_changing_the_run():
    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)
    cell = Cell()
    cell.grip_slips = True
    row, _ = evaluate_one([toward(colour), grab, idle, idle, idle, release], cell=cell)
    assert row["empty_closed_s"] == pytest.approx(0.3, abs=0.01)
    assert (row["ended"], row["picks"]) == ("timeout", [])
    assert row["seconds"] == pytest.approx(30, abs=0.5)


def test_an_opening_that_is_never_reported_leaves_the_empty_time_unknown():
    class Mute(Cell):
        async def is_holding_something(self, **kwargs):
            return SimpleNamespace(is_holding_something=self.held is not None, meta={})

    (colour,), _, _ = evaluate.episode_spec(0, "seen", 1)
    row, _ = evaluate_one(carry(colour), cell=Mute())
    assert row["success"] and row["empty_closed_s"] is None


def test_the_gripper_opening_is_read_from_the_holding_replys_meta():
    assert blocks.opening({"jaw": 0.8, "open": 0.0, "closed": 0.8}) == 0.0
    assert blocks.opening({"jaw": 0.2, "open": 0.0, "closed": 0.8}) == pytest.approx(75.0)
    assert blocks.opening({"input": 1.0}) is None and blocks.opening(None) is None


# -- package_labels.py -----------------------------------------------------------------


def episode_row(seed, tag, success=True, order=("red",), start=1_700_000_000.0):
    spans = [{"kind": "subtask", "text": "pick up the red block", "start": start, "end": start + 1.0},
             {"kind": "subtask", "text": "put the red block in the bin", "start": start + 1.0, "end": start + 2.0},
             {"kind": "motion", "text": "move down", "start": start, "end": start + 2.0}]
    return {"episode": f"episode:{tag}", "seed": seed, "order": list(order), "task": blocks.task_text(order),
            "success": success, "sequence_window": [start, start + 2.0], "spans": spans}


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_the_package_keeps_each_seeds_latest_successful_episode(tmp_path):
    episodes = write_rows(tmp_path / "episodes.jsonl", episode_row(0, "a"), episode_row(1, "b", success=False),
                          episode_row(0, "c"), episode_row(2, "d"), episode_row(2, "e", success=False))
    out = tmp_path / "labels"
    packaging.package(episodes, out)
    assert (out / "episodes.txt").read_text().split() == ["episode:c", "episode:d"]
    spans = pq.read_table(out / "sequence_annotations.parquet")
    assert Counter(spans["episode"].to_pylist()) == {"episode:c": 3, "episode:d": 3}
    stamp = pa.timestamp("us", tz="UTC")
    assert [(f.name, f.type) for f in spans.schema] == [
        ("episode", pa.string()), ("kind", pa.string()), ("text", pa.string()), ("start_time", stamp),
        ("end_time", stamp), ("camera", pa.string()), ("source", pa.string())]
    assert spans["camera"].null_count == spans.num_rows
    assert set(spans["source"].to_pylist()) == {"script"}
    assert spans["start_time"][0].value == 1_700_000_000_000_000
    words = pq.read_table(out / "task_paraphrases.parquet")
    assert [(f.name, f.type) for f in words.schema] == [("task", pa.string()), ("text", pa.string())]
    pairs = set(zip(words["task"].to_pylist(), words["text"].to_pylist()))
    assert pairs == {(blocks.task_text(o), t) for o in blocks.TRAIN_ORDERS for t in wordings.train_wordings(o)}
    said = {t for o in blocks.ORDERS for t in wordings.held_out_wordings(o)}
    assert not said & {t for _, t in pairs}


def test_the_package_refuses_a_held_out_order_and_an_empty_one(tmp_path):
    held = write_rows(tmp_path / "held.jsonl", episode_row(0, "a", order=("blue", "red")))
    with pytest.raises(SystemExit, match="held-out"):
        packaging.package(held, tmp_path / "out")
    failed = write_rows(tmp_path / "failed.jsonl", episode_row(0, "a", success=False))
    with pytest.raises(SystemExit, match="no successful"):
        packaging.package(failed, tmp_path / "out")


def train_labels():
    """TRAIN's label loader, from LEROBOT_TRAINING_DIR or a checkout beside this one."""
    here = Path(__file__).resolve().parents[1]
    root = os.environ.get("LEROBOT_TRAINING_DIR") or here.parent / "viam-lerobot-training" / "lerobot-training"
    path = Path(root) / "model" / "labels.py"
    if not path.exists():
        pytest.skip("no lerobot-training checkout beside this one (set LEROBOT_TRAINING_DIR)")
    spec = importlib.util.spec_from_file_location("train_labels", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_training_script_reads_the_experts_own_labels(tmp_path):
    labels = train_labels()
    cell = Cell()
    run_expert(cell, tmp_path, "--seeds", "7")
    packaging.package(tmp_path / "episodes.jsonl", tmp_path / "labels")
    spans, paraphrases = labels.load_package(tmp_path / "labels")
    (row,) = lines(tmp_path / "episodes.jsonl")
    start, stop = row["sequence_window"]
    ticks = [start + 0.3 + i / 10 for i in range(int((stop - start) * 10) + 1)]  # capture lags both ways
    joined = labels.join(spans, [("s1", [row["episode"]], ticks)])[0]
    assert {r.kind for r in joined} == {"subtask", "motion"} and len(joined) == len(row["spans"])
    assert joined[0].frame == 0
    assert row["task"] in labels.wordings(paraphrases, [row["task"]])


# -- report.py -------------------------------------------------------------------------


def result(controller, seed, success, condition="seen", order=("red",), error="", **extra):
    return {"controller": controller, "condition": condition, "seed": seed, "order": list(order),
            "blocks": len(order), "success": success, "correct": len(order) if success else 0, "error": error,
            "self_driven": False, **extra}


def test_wilson_and_mcnemar():
    assert report.wilson(10, 20) == pytest.approx((0.2993, 0.7007), abs=1e-4)
    assert report.wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert report.wilson(50, 50)[1] == pytest.approx(1.0)
    assert report.mcnemar(10, 2) == pytest.approx(158 / 4096)
    assert report.mcnemar(2, 10) == report.mcnemar(10, 2)
    assert report.mcnemar(0, 0) == report.mcnemar(3, 3) == 1.0


def cells(table, *first):
    """The cells of the rows of a Markdown table that start with `first`."""
    found = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("|")]
    return [row[len(first):] for row in found if row[: len(first)] == list(first)]


def test_report_pairs_fifty_seeds():
    rows = []
    for seed in range(50):
        rows.append(result("a", seed, seed < 40))  # 40/50
        rows.append(result("b", seed, 10 <= seed < 40 or seed in (40, 41)))  # a alone 10, b alone 2
    text = report.report(rows)
    assert cells(text, "seen", "all", "a")[0][:2] == ["40/50", "80% (67-89%)"]
    assert cells(text, "seen", "all", "a vs b") == [["50", "10", "2", "0.039"]]


def test_report_splits_by_condition_and_length_and_leaves_errors_out():
    rows = [result("a", 0, True), result("a", 1, False, order=("red", "blue")),
            result("a", 2, True, condition="held_out", order=("blue", "red")),
            result("a", 3, False, error="RuntimeError: dropped"),
            result("a", 4, False, error="RuntimeError: dropped"), result("a", 4, True),  # rerun
            result("a", 0, False, order=("green",)),  # same seed, another task: another trial
            result("b", 3, True)]
    text = report.report(rows)
    (one,) = cells(text, "seen", "1", "a")
    assert one[0] == "2/3" and one[2] == "2/3" and one[-1] == "2"  # a rerun that worked still counts
    assert cells(text, "seen", "2", "a")[0][0] == "0/1" and cells(text, "seen", "2", "a")[0][2] == "0/2"
    assert cells(text, "held_out", "2", "a")[0][0] == "1/1"
    assert cells(text, "seen", "all", "a")[0][0] == "2/4"
    assert cells(text, "seen", "all", "a vs b") == []  # their only shared seed errored for a


def test_report_names_self_driven_runs_and_counts_unsteered_ones():
    rows = [result("f", 0, False, condition="steer", steered=True, picked="red", ended="mistake"),
            result("f", 1, True, condition="steer", steered=True, picked="red", ended="success"),
            result("f", 2, False, condition="steer", steered=False, picked=None, ended="timeout_unsteered")]
    rows.append(result("f", 0, True) | {"self_driven": True})
    text = report.report(rows)
    header = next(line for line in text.splitlines() if line.startswith("| condition"))
    assert "picked" not in header and "not steered" in header
    (steer,) = cells(text, "steer", "all", "f")
    assert (steer[0], steer[2], steer[4]) == ("1/3", "-", "1")  # nothing is binned, so no blocks placed
    (plain,) = cells(text, "seen", "all", "f (self-driven)")
    assert (plain[2], plain[4]) == ("1/1", "-")


def test_report_counts_runs_that_ended_in_a_controller_error():
    rows = [result("a", 0, False, ended="controller_error"), result("a", 1, False, ended="timeout"),
            result("a", 2, True, ended="success")]
    (one,) = cells(report.report(rows), "seen", "all", "a")
    assert one[0] == "1/3" and one[3] == "1"


def test_report_shows_the_regime_and_starved_ticks_of_each_policy():
    def with_telemetry(controller, seed, seen, fraction, starved):
        return result(controller, seed, True) | {
            "sequential_seen": seen, "sequential_fraction": fraction, "starved_ticks": starved}

    rows = [with_telemetry("a", 0, True, 0.5, 4), with_telemetry("a", 1, False, 0.0, 0),
            result("a", 2, True),  # written before these were recorded
            with_telemetry("b", 0, None, None, None), result("b", 1, True)]
    text = report.report(rows)
    header = [c.strip() for c in text.splitlines()[0].strip("|").split("|")]
    assert header[-3:] == ["sequential regime", "starved ticks per run", "errors"]
    assert cells(text, "seen", "all", "a")[0][-3:-1] == ["1/2 runs, 25% of polls (1 unknown)", "2.0 (1 unknown)"]
    assert cells(text, "seen", "all", "b")[0][-3:-1] == ["unknown", "unknown"]


def test_report_warns_when_a_run_mixes_orders_on_one_seed():
    rows = [result("a", 0, True), result("a", 0, False, order=("green",)), result("b", 0, True)]
    warnings = [line for line in report.report(rows).splitlines() if line.startswith("Warning")]
    assert len(warnings) == 1 and "a" in warnings[0] and "seen" in warnings[0]


def test_report_reads_files_and_refuses_demos(tmp_path, capsys):
    path = write_rows(tmp_path / "eval-a-seen.jsonl", result("a", 10000, True), result("a", 6000, False))
    report.main([str(path)])  # the baseline check's runs, in the same file, stay out of the results
    out = capsys.readouterr().out
    assert cells(out, "seen", "all", "a")[0][0] == "1/1" and "1 run(s) outside seeds 10000-10049" in out
    report.main([str(path), "--seeds", "6000-6019"])
    assert cells(capsys.readouterr().out, "seen", "all", "a")[0][0] == "0/1"
    with pytest.raises(SystemExit, match="not an evaluation"):
        report.main([str(write_rows(tmp_path / "episodes.jsonl", episode_row(0, "a")))])


def test_the_report_counts_bounces_and_early_wrong_blocks():
    rows = [result("a", 0, False, ended="bounced_out"), result("a", 1, True, ended="success"),
            result("a", 2, False, condition="steer", ended="wrong_block_unsteered")]
    text = report.report(rows)
    header = [c.strip() for c in text.splitlines()[0].strip("|").split("|")]

    def cell_of(condition, name):
        (row,) = cells(text, condition, "1", "a")
        return row[header.index(name) - 3]

    assert (cell_of("seen", "bounced out"), cell_of("seen", "wrong block before steering")) == ("1", "-")
    assert (cell_of("steer", "bounced out"), cell_of("steer", "wrong block before steering")) == ("-", "1")


def test_the_report_shows_steps_as_its_own_rows_beside_older_files():
    rows = [result("a", 0, False),  # written before picks and the rest
            result("a", 0, True, condition="steps", ended="success", picks=[], empty_closed_s=0.0, commands=[])]
    text = report.report(rows)
    assert cells(text, "steps", "all", "a")[0][0] == "1/1" and cells(text, "seen", "all", "a")[0][0] == "0/1"


ORDER3 = ("red", "green", "blue")


def paired_rows(condition, outcomes, order=("red",), **extra):
    return [result("a", seed, ok, condition=condition, order=order, **extra) for seed, ok in enumerate(outcomes)]


def test_report_pairs_the_conditions_of_one_run_by_seed():
    rows = paired_rows("steps", [True, True, True, False, True, True])
    rows += paired_rows("seen", [True, False, False, True, False])
    rows.append(result("a", 5, False, condition="seen", error="RuntimeError: dropped"))  # not a pair
    rows += paired_rows("wording", [False, False])
    rows.append(result("a", 2, False, condition="wording", order=("green",)))  # another order: not a pair
    rows += paired_rows("held_out", [False, False, False])
    rows.append(result("b", 0, False, condition="seen"))  # another controller has no steps: nothing to pair
    text = report.report(rows)
    assert cells(text, "steps vs seen", "all", "a") == [["5", "3", "1", "+40", "0.625"]]
    assert cells(text, "steps vs wording", "1", "a") == [["2", "2", "0", "+100", "0.500"]]
    assert cells(text, "seen vs wording", "all", "a") == [["2", "1", "0", "+50", "1.000"]]
    assert "held_out vs" not in text and "vs held_out" not in text
    assert not any(cells(text, name, "all", "b") for name in ("steps vs seen", "seen vs wording"))


def test_report_does_not_pair_a_run_with_its_self_driven_one():
    rows = paired_rows("steps", [True]) + [result("a", 0, False) | {"self_driven": True}]
    assert not cells(report.report(rows), "steps vs seen", "all", "a")


def pick(colour, wanted):
    return {"colour": colour, "wanted": wanted, "seconds": 1.0}


def test_report_shows_each_position_in_the_order_and_the_picks():
    def run(seed, correct, picks, empty, seconds):
        return result("a", seed, correct == 3, condition="steps", order=ORDER3) | {
            "correct": correct, "picks": picks, "empty_closed_s": empty, "seconds": seconds}

    rows = [run(0, 3, [pick("red", "red")], 1.0, 40.0),
            run(1, 1, [pick("red", "red"), pick("blue", "green")], 3.0, 20.0),
            run(2, 0, [pick("green", "red"), pick("blue", "red")], None, 90.0),
            run(3, 2, [], 2.0, 50.0),
            result("a", 4, False, condition="steps", order=ORDER3, error="RuntimeError: dropped")]
    text = report.report(rows)
    header = next(line for line in text.splitlines() if line.startswith("| run | condition"))
    assert [c.strip() for c in header.strip("|").split("|")][3:] == [
        "1st block", "2nd block", "3rd block", "wrong-block picks", "median empty closed s", "median seconds"]
    assert cells(text, "a", "steps", "3") == [["3/4", "2/3", "1/2", "3", "2.0 (1 unknown)", "45.0"]]


def test_report_has_no_position_past_the_blocks_and_says_what_is_unknown():
    rows = [result("a", 0, True, picks=[], empty_closed_s=0.0, seconds=10.0),
            result("a", 1, False, seconds=30.0)]  # written before picks
    (one,) = cells(report.report(rows), "a", "seen", "1")
    assert one == ["1/2", "-", "-", "0 (1 unknown)", "0.0 (1 unknown)", "20.0"]


def test_report_of_files_from_before_picks_has_only_the_two_tables():
    rows = [result("a", 0, True), result("b", 0, False), result("a", 0, True, condition="held_out",
                                                               order=("blue", "red"))]
    text = report.report(rows)
    assert len(text.split("\n\n")) == 2


# -- the README -----------------------------------------------------------------------


def readme():
    return (example_path("language-blocks.json").parent / "README.md").read_text()


def test_the_readmes_controller_config_squeezes_the_grip():
    controller = json.loads(next(part for part in readme().split("```json\n")[1:]
                                 if "vla:controller" in part).split("```")[0])
    assert controller["attributes"]["gripper"]["write_args"] == {"squeeze": 10}


def test_the_readmes_controller_config_leads_the_stream():
    controller = json.loads(next(part for part in readme().split("```json\n")[1:]
                                 if "vla:controller" in part).split("```")[0])
    assert controller["attributes"]["stream_lead_s"] == 0.2


def test_the_readmes_runbook_tries_a_few_demos_first():
    rows = [line for line in readme().splitlines() if line.startswith("| ")]
    stages = [line.split("|")[1].strip() for line in rows]
    assert stages.index("Trial") == stages.index("Demos") - 1
    trial = rows[stages.index("Trial")]
    assert "--seeds 0-9" in trial and "--no-capture" not in trial


def test_the_readmes_dataset_script_keeps_the_key_out_of_tracebacks(tmp_path, monkeypatch):
    from viam.app.viam_client import ViamClient

    assert "<key>" not in readme().split("<<'EOF'")[0].split("### Dataset")[1]
    code = readme().split("<<'EOF'\n")[1].split("\nEOF")[0]

    async def refuse(options):
        raise RuntimeError("unauthenticated: s3cret for 0f0f0f0f-1234-4321-9999-0123456789ab")

    monkeypatch.setattr(ViamClient, "create_from_dial_options", refuse)
    for name, value in (("VIAM_ORG_ID", "org"), ("DATASET_ID", "ds"), ("VIAM_ORG_API_KEY_ID", "0f0f0f0f-1234-4321-9999-0123456789ab"),
                        ("VIAM_ORG_API_KEY", "s3cret")):
        monkeypatch.setenv(name, value)
    labels = tmp_path / "examples" / "language-blocks" / "labels"
    labels.mkdir(parents=True)
    (labels / "episodes.txt").write_text("episode:a\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        exec(compile(code, "dataset", "exec"), {"__name__": "__main__"})  # noqa: S102
    message = str(stopped.value)
    assert "unauthenticated" in message and "s3cret" not in message and "0f0f0f0f-1234-4321-9999-0123456789ab" not in message
