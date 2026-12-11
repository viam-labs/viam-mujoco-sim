"""examples/aloha-bimanual-act: the handover timeline and scoring (handover.py), and the cell config."""

import importlib.util
import json
import sys

import pytest
from conftest import example_path
from test_parcel_sort import MODELS, component


def load(name):
    path = example_path(f"{name}.py")
    sys.path.insert(0, str(path.parent))  # expert.py and eval.py import handover
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolves annotations through sys.modules
    spec.loader.exec_module(module)
    return module


h = load("handover")
LEFT_HOME, RIGHT_HOME = (-250.0, -20.0, 250.0), (250.0, -20.0, 250.0)


def test_bar_start_is_seeded_and_in_range():
    assert h.bar_start(3) == h.bar_start(3) != h.bar_start(4)
    for seed in range(50):
        x, y = h.bar_start(seed)
        assert h.START_X_MM[0] <= x <= h.START_X_MM[1] and h.START_Y_MM[0] <= y <= h.START_Y_MM[1]


def test_track_sample_interpolates_and_steps_the_grip():
    t = h.Track([(0.0, (0.0, 0.0, 0.0), 0.0)])
    d = h.SPEED_MM_S  # one second of travel
    t.move((d, 0.0, 0.0)).set_grip(1.0)
    assert t.sample(0.5) == ((d / 2, 0.0, 0.0), 0.0)
    assert t.sample(1.0) == ((d, 0.0, 0.0), 0.0)  # it settles first
    assert t.sample(1.0 + h.SETTLE_S) == ((d, 0.0, 0.0), 1.0)  # the grip steps at the knot
    assert t.sample(99.0) == ((d, 0.0, 0.0), 1.0)


@pytest.mark.parametrize("seed", h.seeds(h.TRAIN_SEEDS))
def test_plan_hands_over_without_dropping(seed):
    left, right = h.plan(seed, LEFT_HOME, RIGHT_HOME)
    bx, by = h.bar_start(seed)
    grasp = next(k for k in left.knots if k[2] == 1.0)
    assert grasp[1] == (bx - h.END_MM, by, h.GRASP_Z_MM)
    left_open = next(k[0] for k in left.knots if k[0] > grasp[0] and k[2] == 0.0)
    right_close = next(k[0] for k in right.knots if k[2] == 1.0)
    assert right_close < left_open  # the right holds before the left lets go
    end = max(left.t, right.t)
    assert right.sample(end)[1] == 0.0 and left.sample(end)[1] == 0.0
    tx, ty = h.TARGET_MM
    place = [k for k in right.knots if k[2] == 1.0][-1]
    assert place[1] == (tx + h.END_MM, ty, h.GRASP_Z_MM + 2)


@pytest.mark.parametrize("seed", h.seeds(h.TRAIN_SEEDS))
def test_plan_moves_both_arms_at_once(seed):
    left, right = h.plan(seed, LEFT_HOME, RIGHT_HOME)
    hx, hy, hz = h.HANDOFF_MM
    left_arrives = next(k[0] for k in left.knots if k[1] == (hx - h.END_MM, hy, hz))
    right_starts = max(k[0] for k in right.knots if k[1] == RIGHT_HOME)  # its last knot at home
    assert left_arrives - right_starts >= h.OVERLAP_S
    right_descends = next(k[0] for k in right.knots if k[1] == (hx + h.END_MM, hy, hz))
    assert right_descends >= left_arrives  # the right goes down only once the left is there


def test_scored():
    tx, ty = h.TARGET_MM
    rest = h.BAR_W_MM / 2 + h.TABLE_TOP_MM
    assert h.scored((tx + 10, ty - 10, rest), holding=False)
    assert not h.scored((tx + 10, ty, rest), holding=True)
    assert not h.scored((tx + h.TOLERANCE_MM + 1, ty, rest), holding=False)
    assert not h.scored((tx, ty, rest + 50), holding=False)  # still in the air


def test_cell_validates_and_captures_both_spaces():
    cfg = json.loads(example_path("aloha-bimanual-act.json").read_text())
    for item in cfg["components"]:
        if item["model"] in MODELS:
            MODELS[item["model"]].validate_config(component(item))
    items = {c["name"]: c for c in cfg["components"]}
    bar = next(p for p in items["sim-world"]["attributes"]["props"] if p["name"] == h.BAR)
    assert [bar["size"] * s * 1000 for s in bar["scale"]] == pytest.approx([h.BAR_LEN_MM, h.BAR_W_MM, h.BAR_W_MM])
    assert {c["frame"]["parent"] for n, c in items.items() if n.endswith("wrist-cam")} == {"left-arm", "right-arm"}
    resources = {(r["resource_name"], r["method"]) for r in items["capture-control"]["attributes"]["resources"]}
    assert resources == {
        ("left-arm", "JointPositions"), ("left-arm", "EndPosition"),
        ("right-arm", "JointPositions"), ("right-arm", "EndPosition"),
        ("left-gripper", "DoCommand"), ("right-gripper", "DoCommand"),
        ("scene-cam", "GetImages"), ("left-wrist-cam", "GetImages"), ("right-wrist-cam", "GetImages"),
    }


def test_scripts_import():
    load("expert")
    load("eval")
