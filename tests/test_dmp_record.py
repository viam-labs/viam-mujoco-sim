"""The record scripts' offline parts (examples/dmp): arguments, the set's runs, and that every
scripted demonstration in a set passes its own plan checks."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("movement_primitives")
pytest.importorskip("pytransform3d")

sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "dmp"))

import dmp_skill as d
import record_demo as rd
import record_set as rs
import record_wipe as rw
import wipe_skill as w


def test_parse_offset_and_size():
    assert rd.parse_offset("10,-20.5,0") == (10.0, -20.5, 0.0)
    assert rw.parse_size("300x200") == (300.0, 200.0)
    for bad, parse in (("1,2", rd.parse_offset), ("a,b,c", rd.parse_offset), ("300", rw.parse_size), ("0x5", rw.parse_size)):
        with pytest.raises(argparse.ArgumentTypeError):
            parse(bad)


def test_drawer_runs_are_reproducible_distinct_and_in_range():
    runs = rs.drawer_runs(9)
    assert runs == rs.drawer_runs(9)
    assert len({(c, i) for c, i, _ in runs}) == 9
    assert all(abs(v) <= rs.OFFSET_MM for _, _, off in runs for v in off)


def test_drawer_goal_matches_the_sweeps():
    g = d.drawer_goal("cabinet-left", 2)
    assert g == {"pose": {"x": d.HANDLE_OUT_MM, "y": 0.0, "z": d.HANDLE_Z_MM[2], "o_z": 1}, "frame": "cabinet-left"}


def test_every_drawer_run_plans_safe_from_its_offset_start():
    for cab, drawer, off in rs.drawer_runs(9):
        wp = rd.demo_waypoints(cab, drawer, off)  # exits if a phase fails its checks
        q0 = d.start_pose(rd.Chain(), off)[0]
        # the first reach waypoint continues from the offset start, not from ready
        assert np.abs(np.array(wp["reach"][0]) - np.degrees(q0)).max() < 15


def test_default_demo_is_unchanged():
    chain = rd.Chain()
    cabs = d.cabinets_from_config()
    a = d.scripted_recording(chain, d.DEMO_CABINET, cabs[d.DEMO_CABINET], d.DEMO_DRAWER)
    assert np.allclose(a["start_joints_deg"], np.degrees(d.READY_Q), atol=1e-3)


@pytest.mark.parametrize("size", rs.wipe_runs(5))
def test_every_wipe_size_plans_safe(size):
    assert set(rw.demo_waypoints(size)) == {"approach", "press", "wipe"}
