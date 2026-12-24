"""examples/language-blocks: the orders, layouts, wordings, the expert's planned motion, the scoring and the
scene config."""

import importlib.util
import itertools
import json
import math
import sys
from collections import Counter

import pytest
from conftest import example_path
from test_parcel_sort import MODELS, component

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
