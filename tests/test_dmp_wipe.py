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


def test_pressed_flange_is_75_mm_above_the_surface():
    p = w.patch_to_world(np.zeros((1, 3)))[0]
    assert np.allclose(p, w.table_origin() + [0, 0, 75.0])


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


@pytest.fixture(scope="module")
def skill(rec):
    return w.fit(*w.load_wipe(rec))


def test_scale_one_reproduces_the_demo(rec, skill):
    _, p = w.load_wipe(rec)
    y = w.rollout(skill, 200, 200)
    n = min(len(y), len(p))
    assert np.abs(y[:n] - p[:n]).max() < 5.0


@pytest.mark.parametrize("wd,h", w.PATCHES)
def test_scaling_resizes_the_path_exactly(skill, wd, h):
    """The DMP is linear in start, goal and weights: at the demo's duration, scaling all three
    resizes the path."""
    base = w.rollout(skill, 200, 200)
    y = w.rollout(skill, wd, h, duration_s=skill.duration_s)
    assert np.abs(y - base * [wd / 200, h / 200, 1]).max() < 1e-6


def _at_phase(path, n=200):
    s = np.linspace(0, 1, len(path))
    return np.column_stack([np.interp(np.linspace(0, 1, n), s, path[:, i]) for i in range(3)])


@pytest.mark.parametrize("wd,h", w.PATCHES)
def test_a_longer_duration_keeps_the_path(skill, wd, h):
    """Stretching the duration with the path length moves the path little, compared at equal phase."""
    fixed = w.rollout(skill, wd, h, duration_s=skill.duration_s)
    timed = w.rollout(skill, wd, h)
    assert np.abs(_at_phase(timed) - _at_phase(fixed)).max() < 2.0


@pytest.mark.parametrize("wd,h", w.PATCHES)
def test_scaled_rollout_passes_near_every_corner(skill, wd, h):
    y = w.rollout(skill, wd, h)
    for c in w.corners(wd, h):
        assert np.linalg.norm(y[:, :2] - c, axis=1).min() < 10.0, c


def test_every_patch_plans_safe(chain, skill):
    scene = w.cell_scene()
    for wd, h in w.PATCHES:
        plans = w.plan_patch(chain, skill, scene, wd, h)
        bad = {ph: p.summary() for ph, p in plans.items() if not p.ok}
        assert not bad, ((wd, h), bad)


def test_patch_cells():
    cells = w.patch_cells(40, 60)
    assert cells == {f"cell_{r}_{c}" for r in range(3) for c in range(2)}


def test_coverage_and_overspill():
    touched = {"cell_0_0", "cell_0_1", "cell_2_1", "cell_5_5"}
    cov, over = w.coverage(touched, 40, 60)
    assert cov == pytest.approx(50.0) and over == 1


def test_touched_from_readings():
    assert w.touched({"cell_0_0": 0.5, "cell_0_1": 0.1, "cell_1_0": 0.0}) == {"cell_0_0"}


def test_count_stops():
    t = np.arange(0, 3, 0.02)
    x = np.where(t < 1, 100 * t, np.where(t < 1.5, 100.0, 100 + 100 * (t - 1.5)))
    p = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    assert w.count_stops(t, p) == 1
    # rest at the start and a hold at the end don't count
    x = np.interp(t, [0, 0.5, 1.5, 2.0, 2.5, 2.9, 3.0], [0, 0, 100, 100, 200, 300, 300])
    p = np.column_stack([x, 0 * x, 0 * x])
    assert w.count_stops(t, p) == 1
    # repeated timestamps and too few samples don't break it
    assert w.count_stops(np.repeat(t, 2), np.repeat(p, 2, axis=0)) == 1
    assert w.count_stops(t[:3], p[:3]) == 0
    assert w.count_stops(t[:1], p[:1]) == 0
    assert w.count_stops(t, np.column_stack([100 * t, 0 * t, 0 * t])) == 0


@pytest.mark.parametrize("wd,h", w.PATCHES)
def test_timed_rollout_duration_follows_path_length(skill, wd, h):
    want = skill.duration_s * w.path_length(wd, h) / w.path_length(200, 200)
    assert abs(len(w.rollout(skill, wd, h)) * w.d.DT_S - want) < 3 * w.d.DT_S


def test_build_cases_has_every_patch_and_method(rec, tmp_path):
    import json

    import wipe_sweep as s

    path = tmp_path / "demo.json"
    path.write_text(json.dumps(rec))
    cases = s.build_cases(path)
    assert [(c["w"], c["h"], c["method"]) for c in cases] == [
        (wd, h, m) for wd, h in w.PATCHES for m in s.METHODS
    ]
    for c in cases:
        assert c["safe"] and c["approach_deg"] and c["press_deg"]
        assert len(c["corners_world"]) == 8
        assert ("wipe_deg" in c) == (c["method"] == "dmp")


def test_score_rows():
    import wipe_sweep as s

    cases = [
        {"name": "200x200/dmp", "w": 200, "h": 200, "method": "dmp", "safe": True, "plan_s": 0.4}
    ]
    measured = {
        "200x200/dmp": {
            "touched": [f"cell_{r}_{c}" for r in range(10) for c in range(5)] + ["cell_17_19"],
            "compression_mm": [8.0, 12.0],
            "exec_s": 10.2,
            "stops": 0,
        }
    }
    row = s.score(cases, measured)["rows"][0]
    assert row["coverage_pct"] == 50.0 and row["overspill"] == 1 and row["contact_held"]


def test_wipe_playback_joint_steps_stay_under_the_module_cap(rec, tmp_path):
    """The module moves at most 1.2 deg per 20 ms tick (60 deg/s): a waypoint every 20 ms must not
    ask for more, or the module clamps the step and the wipe plays slower than planned."""
    import json

    import wipe_sweep as s

    path = tmp_path / "demo.json"
    path.write_text(json.dumps(rec))
    worst = 0.0
    for c in s.build_cases(path):
        if c["method"] == "dmp":
            q = np.array(c["wipe_deg"])
            worst = max(worst, float(np.abs(np.diff(q, axis=0)).max()))
    print("max wipe joint step deg per waypoint:", worst)
    assert worst < 1.2


def test_load_wipe_commands_the_pressed_height(rec):
    """A recording whose flange sat higher than commanded (the arm gives under the pad's push)
    still fits a wipe at the pressed height."""
    lifted = {**rec, "pose": [row[:2] + [row[2] + 6.0] + row[3:] for row in rec["pose"]]}
    _, p = w.load_wipe(lifted)
    assert np.abs(p[:, 2]).max() == 0.0


def test_wipe_window_covers_only_the_sweep():
    """A run of approach, press at the corner, wipe and lift: the window is the sweep alone."""
    start, touch = np.array([300.0, -180.0]), 340.0
    descent = [[*start, z] for z in np.linspace(500, 325, 20)]  # down to the pressed height at the corner
    press = [[*start, 325.0]] * 5
    sweep = [[300 + x, -180.0, 325.0] for x in np.linspace(1, 200, 40)]
    rise = [[500.0, -180.0, z] for z in np.linspace(345, 500, 20)]
    p = np.array(descent + press + sweep + rise)
    i, j = w.wipe_window(p, start, touch)
    first_away = len(descent) + len(press) + 1  # the sweep's first sample is still within 5 mm of the corner
    assert i == first_away and p[i, 0] > 300 + 5 and p[i - 1, 0] <= 300 + 5
    end = len(descent) + len(press) + len(sweep) - 1  # the last sample before the rise
    assert np.linalg.norm(p[end] - p[j]) >= w.SETTLE_MM > np.linalg.norm(p[end] - p[j + 1])  # trimmed by SETTLE_MM
    assert (p[i : j + 1, 2] < touch).all() and p[end + 1, 2] >= touch
    assert w.wipe_window(np.array(descent + press), start, touch) is None


def test_wipe_window_trims_the_post_wipe_settle():
    t = np.arange(0, 4, 0.02)

    def stops(x):
        p = np.column_stack([x, 0 * x, np.full_like(x, 325.0)])
        i, j = w.wipe_window(p, [0.0, 0.0], 340.0)
        return w.count_stops(t[i : j + 1], p[i : j + 1]), w.count_stops(t[i:], p[i:])

    # decelerates to rest at the end corner (2.6 s), pauses, then settles 8 mm: no false stop once trimmed
    x = np.interp(t, [0, 2.0, 2.6], [0, 100, 200])
    ease = (t >= 2.0) & (t < 2.6)
    x[ease] = 100 + 100 * np.sin((t[ease] - 2.0) / 0.6 * np.pi / 2)
    x[t >= 2.6] = 200
    x[t >= 3.0] = 200 + 8 * np.clip((t[t >= 3.0] - 3.0) / 0.5, 0, 1)
    assert stops(x) == (0, 1)  # untrimmed, the pause then the settle would count
    # a real pause mid-sweep still counts
    assert stops(np.interp(t, [0, 1, 1.6, 2.6, 4.0], [0, 100, 100, 200, 300]))[0] == 1
