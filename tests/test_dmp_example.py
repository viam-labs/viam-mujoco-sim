"""The DMP example's kinematics and primitive (examples/dmp). Pure numpy; skipped without the
example's extra dependencies (movement-primitives, pytransform3d)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("movement_primitives")
pytest.importorskip("pytransform3d")

sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "dmp"))

import dmp_skill as d
import kinematics as k


@pytest.fixture(scope="module")
def chain():
    return k.Chain()


@pytest.fixture(scope="module")
def cabinets():
    return d.cabinets_from_config()


@pytest.fixture(scope="module")
def rec(chain, cabinets):
    """The scripted demo, as record_demo.py plays it: the ideal of what it records."""
    return d.scripted_recording(chain, d.DEMO_CABINET, cabinets[d.DEMO_CABINET], d.DEMO_DRAWER)


@pytest.fixture(scope="module")
def skill(rec, cabinets):
    return d.fit_skill(rec, cabinets)


@pytest.fixture(scope="module")
def cases(chain, skill, cabinets):
    scene = d.cell_scene(cabinets)
    out = []
    for cab, i in d.handles(cabinets):
        plans = d.plan_phases(chain, d.plan_handle(skill, d.grasp_pose(cabinets[cab], i)), scene, cab)
        out.append({"name": f"{cab}/drawer_{i}", "safe": all(p.ok for p in plans.values()),
                    "checks": {ph: p.summary() for ph, p in plans.items()}})
    return out


@pytest.mark.parametrize("ov", [(0, 0, -1, 180), (0, 0, 1, 30), (0.3, -0.5, 0.8, -70), (1, 0, 0, 10)])
def test_orientation_vector_round_trip(ov):
    r = k.ov_to_matrix(*ov)
    back = k.ov_to_matrix(*k.matrix_to_ov(r))
    assert k.angle_between_deg(r, back) < 1e-6


def test_fk_matches_sim_end_position(chain):
    """GetEndPosition from the sim UR5e at these joints. The sim reports from its MuJoCo model,
    which sits about 0.7 mm off the SVA file the planner uses."""
    cases = [
        ([-90, -90, 90, -90, -90, 0], [-134.0, 492.0, 488.0], (0, 0, -1, 180)),
        ([-30, -100, 80, -70, -90, 30], [-408.7, 81.2, 615.6], (0, 0, -1, 150)),
    ]
    for q_deg, p_sim, ov_sim in cases:
        r, p = chain.fk(np.radians(q_deg))
        assert np.linalg.norm(p - p_sim) < 1.0
        assert k.angle_between_deg(r, k.ov_to_matrix(*ov_sim)) < 0.01


def test_ik_converges_from_nearby_seed(chain):
    q = np.radians([-120, -95, 100, -95, -90, -30])
    r, p = chain.fk(q)
    sol, ok = chain.ik(r, p + [40, -25, 30], q)
    r2, p2 = chain.fk(sol)
    assert ok
    assert np.linalg.norm(p2 - (p + [40, -25, 30])) < 0.05
    assert k.angle_between_deg(r, r2) < 0.01


def test_link_capsules_sit_on_their_own_link(chain):
    """In the SVA file a link's geometry is placed in the link's start frame (the base capsule's
    centre is z=130, half its 260 mm length; the upper arm's is x=-212.5, half of -425). A probe at
    the foot of the base, inside its capsule, must collide."""
    probe = k.Box("probe", np.array([-1.0, -1.0, 19.0]), np.array([1.0, 1.0, 21.0]))
    scene = k.Scene([probe], skip_links=())
    assert scene.clearances(chain, np.radians([-90, -90, 90, -90, -90, 0]))["probe"] < 0


def test_oriented_box_distance():
    box = k.Box("b", np.full(3, -10.0), np.full(3, 10.0), k.rot_z(np.radians(45.0)), np.array([100.0, 0, 0]))
    inside = np.array([112.0, 0.0, 0.0])  # inside the turned box, 2 mm outside an unturned one
    assert k._segment_box_distance(inside, inside, box) == 0.0
    above = np.array([100.0, 0.0, 25.0])
    assert abs(k._segment_box_distance(above, above, box) - 15.0) < 1e-9
