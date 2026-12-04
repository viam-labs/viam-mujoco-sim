"""The DMP wipe example (examples/dmp/wipe_skill.py). Skipped without movement-primitives and
pytransform3d."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("movement_primitives")
pytest.importorskip("pytransform3d")

sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "dmp"))

import kinematics as k
import wipe_skill as w


@pytest.fixture(scope="module")
def chain():
    return k.Chain()


@pytest.fixture(scope="module")
def rec(chain):
    """The scripted demo, as record_wipe.py plays it."""
    return w.scripted_recording(chain)


def test_table_origin_from_config():
    assert np.allclose(w.table_origin(), [300.0, -180.0, 250.0])


def test_corners_zigzag_four_lanes():
    c = w.corners(200, 300)
    assert c.tolist() == [
        [0, 0],
        [200, 0],
        [200, 100],
        [0, 100],
        [0, 200],
        [200, 200],
        [200, 300],
        [0, 300],
    ]


def test_pressed_flange_is_80_mm_above_the_surface():
    p = w.patch_to_world(np.zeros((1, 3)))[0]
    assert np.allclose(p, w.table_origin() + [0, 0, 80.0])


def test_tool_points_down_with_the_pad_across_the_lanes():
    assert np.allclose(w.R_TOOL[:, 2], [0, 0, -1])
    assert np.allclose(w.R_TOOL[:, 0], [0, 1, 0])  # the pad's 100 mm side along y
    assert abs(np.linalg.det(w.R_TOOL) - 1) < 1e-12


def test_demo_wipe_is_the_200_mm_zigzag(rec):
    t, p = w.load_wipe(rec)
    assert abs(t[-1] - (w.path_length(200, 200) / w.SPEED_MM_S + w.RAMP_S)) < 0.05
    for c in w.corners(200, 200):
        assert np.linalg.norm(p[:, :2] - c, axis=1).min() < 10.0
    assert np.abs(p[:, 2]).max() < 1e-6


def test_lane_spacing_passes_the_pad_only_on_the_tallest_patches():
    over = [(wd, h) for wd, h in w.PATCHES if h / (w.LANES - 1) > w.PAD_ACROSS_MM]
    assert over == [(400, 360), (200, 360)]
