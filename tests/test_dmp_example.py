"""The DMP example's kinematics and primitive (examples/dmp). Pure numpy; skipped without the
example's extra dependencies (movement-primitives, pytransform3d)."""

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
def fitted():
    demo = d.scripted_demo()
    return demo, d.fit(demo)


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


def test_replay_at_demo_goal_follows_demo(fitted):
    demo, dmp = fitted
    traj = d.rollout(dmp, d.DEMO_GOAL_MM, d.DEMO_GOAL_R)
    assert np.linalg.norm(traj.p_mm[-1] - d.DEMO_GOAL_MM) < 0.1
    assert np.abs(traj.p_mm - demo.p_mm).max() < 5.0
    assert d.shape_error_mm(demo, traj) < 2.0


def test_rollout_converges_on_new_goal(fitted):
    _demo, dmp = fitted
    goal = d.sample_goals(n=1, seed=3)[0]
    traj = d.rollout(dmp, goal.p_mm, goal.r)
    assert np.linalg.norm(traj.p_mm[-1] - goal.p_mm) < 0.1
    assert k.angle_between_deg(traj.r[-1], goal.r) < 0.01


def test_replay_plan_is_clear_and_in_limits(chain, fitted):
    _demo, dmp = fitted
    q0 = d.solve_start(chain, d.DEMO_START_MM, d.DEMO_START_R)
    plan = d.plan_joints(chain, d.rollout(dmp, d.DEMO_GOAL_MM, d.DEMO_GOAL_R), q0)
    assert plan.ik_ok and plan.in_limits and plan.collision_free
    assert plan.max_step_deg < 2.0


def test_collision_check_sees_the_table(chain):
    q = np.radians([-90, -90, 90, -90, -90, 0])
    clear = k.dmp_cell_scene().clearances(chain, q)
    assert clear["table"] > 0
    # flange 50 mm over the table top with a 175 mm gripper hanging down: in collision
    r, _ = chain.fk(q)
    low, ok = chain.ik(r, np.array([500.0, 0.0, 55.0]), q, iters=500)
    assert ok
    assert k.dmp_cell_scene().clearances(chain, low)["table"] < 0
