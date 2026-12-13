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
def cases(rec, tmp_path_factory):
    import dmp_sweep as s

    path = tmp_path_factory.mktemp("demo") / "demo.json"
    path.write_text(json.dumps(rec))
    return s.build_cases(path)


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


def test_grasp_poses_face_each_cabinet(cabinets):
    assert len(d.handles(cabinets)) == 9
    for cab, i in d.handles(cabinets):
        pc, rc = d.frame_pose(cabinets[cab])
        p, r = d.grasp_pose(cabinets[cab], i)
        assert np.allclose(r[:, 2], -rc[:, 0], atol=1e-9)  # tool points into the cabinet
        assert np.allclose(r[:, 0], [0, 0, 1], atol=1e-9)  # fingers open up and down
        assert abs(p[2] - d.HANDLE_Z_MM[i]) < 1e-9
        out = (p - pc) @ rc[:, 0]
        assert abs(out - (d.HANDLE_OUT_MM + d.TCP_MM - d.GRASP_DEPTH_MM)) < 1e-9


def test_recording_round_trips_through_json(rec):
    assert json.loads(json.dumps(rec)) == rec


def test_recording_splits_into_its_phases(rec):
    demo = d.load_demo(rec)
    durations = {ph: float(demo[ph].t[-1]) for ph in d.PHASES}
    assert durations == pytest.approx(
        {"reach": d.REACH_S, "move_in": d.MOVE_IN_S, "pull": d.PULL_S, "retreat": d.RETREAT_S}, abs=0.011
    )
    for a, b in zip(d.PHASES, d.PHASES[1:]):  # each phase starts where the last ended
        assert np.linalg.norm(demo[a].p_mm[-1] - demo[b].p_mm[0]) < 0.5


def test_demo_handle_reproduces_the_demo(skill, cabinets):
    trajs = d.plan_handle(skill, d.grasp_pose(cabinets[d.DEMO_CABINET], d.DEMO_DRAWER))
    for ph in d.PHASES[1:]:
        assert np.abs(trajs[ph].p_mm - skill.demo[ph].p_mm).max() < 1e-6
    n = min(len(trajs["reach"].p_mm), len(skill.demo["reach"].p_mm))
    assert np.abs(trajs["reach"].p_mm[:n] - skill.demo["reach"].p_mm[:n]).max() < 5.0
    assert d.shape_error_mm(skill.demo["reach"], trajs["reach"]) < 2.0


def test_reach_ends_where_the_move_in_starts(skill, cabinets):
    for cab, i in d.handles(cabinets):
        trajs = d.plan_handle(skill, d.grasp_pose(cabinets[cab], i))
        reach, move_in = trajs["reach"], trajs["move_in"]
        assert np.linalg.norm(reach.p_mm[-1] - move_in.p_mm[0]) < 1.0, (cab, i)
        assert k.angle_between_deg(reach.r[-1], move_in.r[0]) < 0.1, (cab, i)


def test_pull_follows_a_turned_cabinets_slide_axis(skill, cabinets):
    frame = cabinets["cabinet-left"]
    _, rc = d.frame_pose(frame)
    gp, gr = d.grasp_pose(frame, 0)
    pull = d.plan_handle(skill, (gp, gr))["pull"]
    off = pull.p_mm - gp
    along = off @ rc[:, 0]
    across = off - np.outer(along, rc[:, 0])
    assert np.linalg.norm(across, axis=1).max() < 2.0
    assert abs(along[-1] - d.PULL_MM) < 1.0
    assert max(k.angle_between_deg(r, gr) for r in pull.r) < 0.1


def test_grasp_touches_only_the_target_front(chain, skill, cabinets):
    scene = d.cell_scene(cabinets)
    trajs = d.plan_handle(skill, d.grasp_pose(cabinets[d.DEMO_CABINET], d.DEMO_DRAWER))
    plans = d.plan_phases(chain, trajs, scene, d.DEMO_CABINET)
    clear = scene.clearances(chain, plans["move_in"].q[-1])
    front = f"{d.DEMO_CABINET}/front"
    assert clear[front] < 0  # why move-in and pull skip it
    assert min(v for name, v in clear.items() if name != front) > 0


def test_home_to_ready_is_clear(chain, cabinets):
    """The joint move run_on_machine and record_demo make after reset."""
    scene = d.cell_scene(cabinets)
    for s in np.linspace(0.0, 1.0, 50):
        q = d.HOME_Q + s * (d.READY_Q - d.HOME_Q)
        assert min(scene.clearances(chain, q).values()) > 0, s


def test_every_handle_plans_safe(cases):
    bad = {c["name"]: c["checks"] for c in cases if not c["safe"]}
    assert not bad, bad


def test_sweep_plans_and_scores_every_handle(cases):
    import dmp_sweep as s

    assert [c["name"] for c in cases] == [f"{c}/drawer_{i}" for c, i in d.handles(d.cabinets_from_config())]
    assert all(c["safe"] for c in cases)
    measured = {cases[0]["name"]: {"opened_mm": 197.0, "holding": True},
                cases[1]["name"]: {"opened_mm": 120.0, "holding": True}}
    report = s.score(cases, measured)
    rows = {r["name"]: r for r in report["rows"]}
    assert rows[cases[0]["name"]]["opened"] and rows[cases[0]["name"]]["held"]
    assert not rows[cases[1]["name"]]["opened"] and not rows[cases[1]["name"]]["held"]
    assert report["summary"] == {"handles": 9, "safe": 9, "run": 2, "opened": 1, "held": 1, "failed": 0}
    with_error = s.score(cases, {**measured, cases[2]["name"]: {"error": "x"}})
    failed = {r["name"]: r for r in with_error["rows"]}[cases[2]["name"]]
    assert failed["error"] == "x" and not failed["opened"] and not failed["held"]
    kept = s.score(cases, {cases[0]["name"]: {"opened_mm": 197.0, "holding": True, "found_err_mm": 3.2}})
    assert kept["rows"][0]["found_err_mm"] == 3.2
    assert with_error["summary"]["run"] == 2 and with_error["summary"]["failed"] == 1
