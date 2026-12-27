"""examples/language-blocks/steer.py: the two-bin, six-block scene."""

import hashlib
import importlib.util
import itertools
import json
import math
import sys
import time

import numpy as np
import pytest
from conftest import example_path
from test_parcel_sort import MODELS, component

from mujoco_module.models import obstacle as obstacle_module
from mujoco_module.models.camera import MujocoCamera

CELL_MODELS = {**MODELS, "viam-labs:mujoco-sim:camera": MujocoCamera}
HERE = example_path("steerable-blocks.json").parent


def load():
    sys.path.insert(0, str(HERE))  # steer.py imports blocks, as a script run from its folder does
    try:
        spec = importlib.util.spec_from_file_location("steer", HERE / "steer.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(HERE))
    return module


steer = load()
b = steer.b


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
