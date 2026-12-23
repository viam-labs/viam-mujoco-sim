import threading
import time

import numpy as np
import pytest

from conftest import BLOCK
from mujoco_module.handles import BaseHandle, CameraHandle
from mujoco_module.sim import WorldConfig
from mujoco_module.viewer_stats import StageTimes


# The fixture's world is a 3 cm block on a plain floor, which looks much the same from
# anywhere: tests that compare views need something big and off centre to see.
LANDMARK = {
    "name": "landmark",
    "type": "cube",
    "size": 0.4,
    "position": [0.3, -0.4, 0.2],
    "color": [0.9, 0.1, 0.1],
    "fixed": True,
}
SCENE = WorldConfig.from_attrs({"props": [BLOCK, LANDMARK]})


def draw(sim, session, times=None):
    return sim.render_view(session, 640, 480, 60.0, times or StageTimes())


def aim(sim, position, target):
    """One fresh viewer, driven to this view and rendered: (rgb, seq)."""
    session = sim.viewer_session(f"v{len(sim.viewers)}", (3, 3, 2), (0, 0, 0))
    session.join("x")
    session.set_view("x", 1, session.state("x")["view"]["epoch"], position, target)
    return draw(sim, session)


def follower(sim, body):
    """A session whose driver follows body."""
    session = sim.viewer_session("v", (1.5, 1.0, 1.0), (0.3, 0, 0))
    session.join("x")
    session.follow("x", body, sim.origin_of)
    return session


def difference(a, b):
    return np.abs(a.astype(int) - b.astype(int)).mean()


def test_free_camera_matches_a_named_camera(sim):
    sim.configure_world(SCENE)
    named = CameraHandle(sim, "cam", {"position": [1.2, 1.2, 1.0], "target": [0.3, 0, 0.0], "width": 640, "height": 480})
    rgb, seq = aim(sim, (1.2, 1.2, 1.0), (0.3, 0, 0.0))
    assert seq == 1
    assert difference(rgb, named.get_rgb()) < 2


def test_moving_the_view_does_not_rebuild(sim):
    sim.configure_world(SCENE)
    generation = sim.generation
    a, _ = aim(sim, (1, 1, 1), (0, 0, 0))
    b, _ = aim(sim, (-1, 1, 1), (0, 0, 0))
    assert sim.generation == generation and difference(a, b) > 1


def test_straight_down_renders(sim):
    rgb, _ = aim(sim, (0.3, 0, 1), (0.3, 0, 0))
    assert rgb.std() > 1


def test_straight_down_keeps_the_last_heading(sim):
    session = sim.viewer_session("v", (0.3, 1, 1), (0.3, 0, 0))  # looking along -Y
    session.join("x")
    draw(sim, session)
    session.set_view("x", 1, session.state("x")["view"]["epoch"], (0.3, 0, 1), (0.3, 0, 0))
    draw(sim, session)
    assert session.last_azimuth == pytest.approx(-90.0)


def test_fov_and_near_plane_are_restored(sim):
    before = sim.model.vis.global_.fovy, sim.model.vis.map.znear
    aim(sim, (1, 1, 1), (0, 0, 0))
    assert (sim.model.vis.global_.fovy, sim.model.vis.map.znear) == before


def test_fov_is_restored_when_drawing_fails(sim, monkeypatch):
    before = sim.model.vis.global_.fovy
    during = []

    def fail(*args):
        during.append(sim.model.vis.global_.fovy)
        raise RuntimeError("no GL")

    monkeypatch.setattr(sim, "_renderer", fail)
    with pytest.raises(RuntimeError, match="no GL"):
        aim(sim, (1, 1, 1), (0, 0, 0))
    assert during == [60.0] and sim.model.vis.global_.fovy == before


def test_each_frame_is_timed(sim):
    times = StageTimes()
    draw(sim, sim.viewer_session("v", (1, 1, 1), (0, 0, 0)), times)
    stats = times.snapshot()
    assert stats["sim_wait"]["count"] == 1
    assert stats["wait"]["count"] == 1 and stats["render"]["count"] == 1
    assert stats["render"]["median_ms"] > 0


HOLD = 0.1  # how long the sim thread is kept busy, seconds


def assert_one_wait_covering_the_hold(times, stage, other):
    """One image: a sample in each waiting stage, and the hold in `stage` alone."""
    stats = times.snapshot()
    assert stats["sim_wait"]["count"] == 1 and stats["wait"]["count"] == 1
    assert stats[stage]["median_ms"] >= HOLD * 900
    assert stats[other]["median_ms"] < HOLD * 500


def test_sim_wait_covers_a_busy_sim_thread(running_sim):
    running_sim.configure_world(SCENE)
    session = running_sim.viewer_session("v", (1, 1, 1), (0, 0, 0))
    busy = threading.Event()

    def hold():
        busy.set()
        # count the hold from when the frame is queued behind it, so a slow machine can't shorten it
        while running_sim._tasks.empty():
            time.sleep(0.001)
        time.sleep(HOLD)

    holder = threading.Thread(target=running_sim.run, args=(hold,))
    holder.start()
    assert busy.wait(5)
    times = StageTimes()
    draw(running_sim, session, times)
    holder.join(5)
    assert_one_wait_covering_the_hold(times, "sim_wait", "wait")


def test_sim_wait_covers_a_busy_sim_thread_without_a_render_thread(sim, monkeypatch):
    run = sim.run

    def busy(fn):
        time.sleep(HOLD)
        return run(fn)

    monkeypatch.setattr(sim, "run", busy)
    times = StageTimes()
    draw(sim, sim.viewer_session("v", (1, 1, 1), (0, 0, 0)), times)
    assert_one_wait_covering_the_hold(times, "sim_wait", "wait")


def test_wait_covers_a_busy_render_thread(running_sim):
    running_sim.configure_world(SCENE)
    session = running_sim.viewer_session("v", (1, 1, 1), (0, 0, 0))
    draw(running_sim, session)  # makes the renderer, which is slow the first time
    busy = threading.Event()

    def hold():
        busy.set()
        time.sleep(HOLD * 2)  # the snapshot of this scene takes far less than the spare

    running_sim._render_pool.submit(hold)
    assert busy.wait(5)
    times = StageTimes()
    draw(running_sim, session, times)
    assert_one_wait_covering_the_hold(times, "wait", "sim_wait")


@pytest.mark.parametrize("fixture", ["sim", "running_sim"])
def test_wait_covers_taking_the_snapshot(fixture, request, monkeypatch):
    sim = request.getfixturevalue(fixture)
    sim.configure_world(SCENE)
    session = sim.viewer_session("v", (1, 1, 1), (0, 0, 0))
    draw(sim, session)
    capture = session.capture

    def slow(origin_of):
        view = capture(origin_of)
        time.sleep(HOLD)  # a move that arrives now misses this frame
        return view

    monkeypatch.setattr(session, "capture", slow)
    times = StageTimes()
    draw(sim, session, times)
    assert_one_wait_covering_the_hold(times, "wait", "sim_wait")


def test_a_failed_snapshot_is_not_timed(sim, monkeypatch):
    session = sim.viewer_session("v", (1, 1, 1), (0, 0, 0))

    def fail(*args):
        raise RuntimeError("no view")

    monkeypatch.setattr(session, "capture", fail)
    times = StageTimes()
    with pytest.raises(RuntimeError, match="no view"):
        draw(sim, session, times)
    stats = times.snapshot()
    assert stats["wait"]["count"] == 0 and stats["sim_wait"]["count"] == 0


def test_followable_lists_bases_then_movable_props(sim):
    BaseHandle(sim, "rover", {"asset": "viam_rover"})
    assert sim.followable() == ["rover", "pick_block"]
    assert sim.origin_of("rover") is not None and sim.origin_of("nope") is None


def test_fixed_props_cannot_be_followed(sim):
    sim.configure_world(WorldConfig.from_attrs({"props": [{**BLOCK, "fixed": True}]}))
    assert sim.followable() == [] and sim.origin_of("pick_block") is None


def test_followed_prop_stays_centred(sim):
    session = follower(sim, "pick_block")
    before = session.capture(sim.origin_of)
    pose = sim.get_prop_pose("pick_block")
    x, y, z = pose["position"]
    sim.set_prop_pose("pick_block", [x + 1.0, y, z], pose["orientation_wxyz"])
    after = session.capture(sim.origin_of)
    assert np.subtract(after.target, before.target) == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert np.subtract(after.position, before.position) == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)


def test_a_frame_s_view_and_state_come_from_one_step(running_sim, monkeypatch):
    running_sim.configure_world(WorldConfig.from_attrs({"props": [BLOCK], "real_time": False}))
    session = running_sim.viewer_session("v", (1.5, 1.0, 1.0), (0, 0, 0))
    session.join("x")
    running_sim.run(lambda: session.follow("x", "pick_block", running_sim.origin_of))
    # the offset is zero, so a frame's target is wherever the block was when it was captured
    session.set_view("x", 1, session.state("x")["view"]["epoch"], (1.0, 1.0, 1.0), (0, 0, 0))

    def carry(dt):  # every step, on the sim thread
        running_sim.data.joint("pick_block").qpos[0] += 1e-4

    running_sim.run(lambda: running_sim.step_callbacks.__setitem__("carry", carry))
    drawn = []  # (what the camera looks at, where the block is in the state drawn)
    draw_frame = running_sim._draw

    def record(model, data, lights, camera, *args):
        drawn.append((camera.lookat.copy(), data.body("pick_block").xpos.copy()))
        return draw_frame(model, data, lights, camera, *args)

    monkeypatch.setattr(running_sim, "_draw", record)
    for _ in range(20):
        running_sim.render_view(session, 64, 48, 60.0, StageTimes())
    for lookat, block in drawn:
        assert lookat == pytest.approx(block, abs=1e-12)
    assert drawn[-1][1][0] - drawn[0][1][0] > 1e-3  # it did move while we watched


def test_removed_prop_stops_following_without_a_jump(sim):
    session = follower(sim, "pick_block")
    before = session.capture(sim.origin_of)
    sim.configure_world(WorldConfig.from_attrs({}))
    draw(sim, session)
    assert session.state("x")["view"]["follow"] is None
    after = session.capture(sim.origin_of)
    assert after.position == pytest.approx(before.position, abs=1e-12)
    assert after.target == pytest.approx(before.target, abs=1e-12)


def test_session_survives_asking_again(sim):
    a = sim.viewer_session("v", (3, 3, 2), (0, 0, 0.5))
    a.join("x")
    assert sim.viewer_session("v", (1, 1, 1), (0, 0, 0)) is a and a.state("x")["joined"]


def test_renders_while_paused(running_sim):
    running_sim.configure_world(SCENE)
    running_sim.pause()
    before = running_sim.status()["sim_time"]
    a, _ = aim(running_sim, (1, 1, 1), (0, 0, 0))
    b, _ = aim(running_sim, (-1, 1, 1), (0, 0, 0))
    assert difference(a, b) > 1
    assert running_sim.status()["sim_time"] == before
