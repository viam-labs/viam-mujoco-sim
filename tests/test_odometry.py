import math

import mujoco
import pytest

from mujoco_module.handles import BaseHandle
from mujoco_module.odometry import OdometryHandle, odometry_geo_point
from mujoco_module.sim import Contribution
from test_base import finish, frame_pose, pose


@pytest.fixture
def rover(sim):
    return BaseHandle(sim, "rover", {"asset": "viam_rover"})


def odom(sim, **attrs):
    return OdometryHandle(sim, "odometry", {"base": "rover", **attrs})


def test_exact_odometry_tracks_the_rover(sim, rover):
    sensor = odom(sim)
    finish(sim, rover.move_straight(0.5, 0.2)).result()
    finish(sim, rover.spin(math.radians(90), math.radians(90))).result()
    rover.set_velocity(0.2, math.radians(30))
    sim.advance(1.5)
    rover.stop()
    sim.advance(0.3)
    reading = sensor.read()
    x, y, yaw = pose(sim)
    assert (reading.x, reading.y) == pytest.approx((x, y), abs=0.005)
    assert reading.yaw == pytest.approx(yaw, abs=math.radians(0.5))


def test_velocities_are_in_the_body_frame(sim, rover):
    sensor = odom(sim)
    finish(sim, rover.spin(math.radians(90), math.radians(90))).result()
    rover.set_velocity(0.3, 0.0)
    sim.advance(0.5)
    reading = sensor.read()
    # facing world -X now, but the body frame is still +Y forward
    assert (reading.lateral, reading.forward) == pytest.approx((0.0, 0.3), abs=1e-3)
    assert reading.yaw_rate == pytest.approx(0.0, abs=1e-3)
    rover.set_velocity(0.0, math.radians(60))
    sim.advance(0.5)
    assert sensor.read().yaw_rate == pytest.approx(math.radians(60), abs=1e-3)


def test_scale_error_stretches_distance(sim, rover):
    sensor = odom(sim, linear_scale_error=0.02)
    finish(sim, rover.move_straight(1.0, 0.25)).result()
    sim.advance(0.3)
    reading = sensor.read()
    assert pose(sim)[1] == pytest.approx(1.0, abs=0.01)
    assert reading.y == pytest.approx(1.02 * pose(sim)[1], abs=0.002)


def test_scale_error_stretches_turns_too(sim, rover):
    # both wheels count long, so a turn reads long by the same fraction
    sensor = odom(sim, linear_scale_error=0.02)
    finish(sim, rover.spin(math.radians(90), math.radians(45))).result()
    sim.advance(0.3)
    assert sensor.read().yaw == pytest.approx(1.02 * pose(sim)[2], abs=math.radians(0.01))


def test_track_scale_error_scales_turns_only(sim, rover):
    sensor = odom(sim, track_scale_error=-0.01)
    finish(sim, rover.spin(math.radians(180), math.radians(45))).result()
    sim.advance(0.3)
    turned = math.remainder(pose(sim)[2], 2 * math.pi) % (2 * math.pi)
    assert sensor.read().yaw == pytest.approx(0.99 * turned, abs=math.radians(0.01))
    sensor.reset_odometry()
    finish(sim, rover.move_straight(1.0, 0.25)).result()
    sim.advance(0.3)
    reading = sensor.read()
    assert (reading.x, reading.y, reading.yaw) == pytest.approx((0.0, 1.0, 0.0), abs=0.005)


def test_wheel_mismatch_curves_a_straight_drive(sim, rover):
    mismatch = 0.01
    track = sim.bases["rover"].base.track
    sensor = odom(sim, wheel_mismatch=mismatch)
    finish(sim, rover.move_straight(1.0, 0.25)).result()
    sim.advance(0.3)
    reading = sensor.read()
    distance = pose(sim)[1]
    # the right wheel counts more: odometry thinks it curved left (counter-clockwise, toward -X)
    assert reading.yaw == pytest.approx(mismatch * distance / track, rel=0.01)
    assert reading.x == pytest.approx(-mismatch * distance**2 / (2 * track), rel=0.02)
    assert reading.y == pytest.approx(distance, abs=0.002)


def test_track_m_overrides_the_bases_track(sim, rover):
    inferred = odom(sim, wheel_mismatch=0.01)
    given = OdometryHandle(sim, "given", {"base": "rover", "wheel_mismatch": 0.01,
                                         "track_m": 2 * sim.bases["rover"].base.track})
    finish(sim, rover.move_straight(1.0, 0.25)).result()
    assert given.read().yaw == pytest.approx(inferred.read().yaw / 2, rel=1e-6)


def test_wheel_errors_cancel_driving_back_and_stay_put_when_parked(sim, rover):
    sensor = odom(sim, linear_scale_error=0.01, wheel_mismatch=0.001, track_scale_error=-0.01)
    finish(sim, rover.move_straight(1.0, 0.25)).result()
    sim.advance(0.3)
    there = sensor.read()
    assert (there.y, there.yaw) != (0.0, 0.0)
    sim.advance(5.0)  # parked: wheels don't turn, so nothing accumulates
    parked = sensor.read()
    assert (parked.x, parked.y, parked.yaw) == pytest.approx((there.x, there.y, there.yaw), abs=1e-9)
    finish(sim, rover.move_straight(-1.0, 0.25)).result()
    sim.advance(0.3)
    back = sensor.read()
    x, y, _ = pose(sim)
    assert (back.x, back.y, back.yaw) == pytest.approx((x, y, 0.0), abs=1e-4)


def test_wheel_mismatch_needs_a_track_width(sim):
    def build(spec):
        cart = spec.worldbody.add_body(name="cart", pos=[0, 0, 0.5])
        cart.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05], contype=0, conaffinity=0)
        cart.add_site(name="cart/viam_frame")

    sim.set_contribution("cart", Contribution(build=build))
    with pytest.raises(RuntimeError, match="set track_m"):
        OdometryHandle(sim, "odometry", {"base": "cart", "wheel_mismatch": 0.001}).read()
    sensor = OdometryHandle(sim, "other", {"base": "cart", "wheel_mismatch": 0.001, "track_m": 0.5})
    assert sensor.read().yaw == 0.0


def test_a_base_registers_for_its_odometry_until_closed(sim, rover):
    assert sim.bases["rover"] is rover
    rover.close()
    assert "rover" not in sim.bases


def test_heading_drift_accumulates_while_parked(sim, rover):
    sensor = odom(sim, heading_drift_dps=1.0)
    sim.advance(2.0)
    reading = sensor.read()
    assert reading.yaw == pytest.approx(math.radians(2.0), abs=math.radians(0.01))
    assert reading.yaw_rate == pytest.approx(math.radians(1.0))
    assert (reading.x, reading.y) == pytest.approx((0.0, 0.0), abs=1e-6)


def test_odometry_starts_at_zero_facing_the_rovers_forward(sim):
    rotated = BaseHandle(
        sim, "rover", {"asset": "viam_rover", "position": [1.0, -2.0, 0.0],
                       "orientation_wxyz": [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]},
    )
    sensor = odom(sim)
    finish(sim, rotated.move_straight(0.4, 0.2)).result()
    sim.advance(0.3)
    reading = sensor.read()
    assert (reading.x, reading.y, reading.yaw) == pytest.approx((0.0, 0.4, 0.0), abs=0.005)


def test_integration_does_not_depend_on_read_rate(sim, rover):
    polled, unpolled = odom(sim), OdometryHandle(sim, "other", {"base": "rover"})
    rover.set_velocity(0.3, math.radians(40))
    for _ in range(100):
        sim.advance(0.01)
        polled.read()
    a, b = polled.read(), unpolled.read()
    assert (a.x, a.y, a.yaw) == (b.x, b.y, b.yaw)


def test_reset_and_reset_odometry_zero_the_pose(sim, rover):
    sensor = odom(sim)
    rover.set_velocity(0.3, 0.5)
    sim.advance(1.0)
    assert sensor.read().y != 0.0
    sensor.reset_odometry()
    reading = sensor.read()
    assert (reading.x, reading.y, reading.yaw) == (0.0, 0.0, 0.0)
    sim.advance(0.5)
    sim.reset()
    reading = sensor.read()
    assert (reading.x, reading.y, reading.yaw) == (0.0, 0.0, 0.0)


def test_missing_base_errors_until_it_is_added(sim):
    sensor = odom(sim)
    with pytest.raises(RuntimeError, match="base 'rover' is not in the scene"):
        sensor.read()
    sim.advance(0.1)  # the callback must survive steps without a base
    assert "odom:odometry" in sim.step_callbacks
    rover = BaseHandle(sim, "rover", {"asset": "viam_rover"})
    rover.set_velocity(0.2, 0.0)
    sim.advance(0.5)
    assert sensor.read().forward == pytest.approx(0.2, abs=1e-3)


def test_close_detaches(sim, rover):
    sensor = odom(sim)
    sensor.close()
    assert "odom:odometry" not in sim.step_callbacks
    assert "odometry" not in sim._contributions


def test_geo_point_matches_rdk_wheeled_odometry():
    assert odometry_geo_point(0.0, 0.0) == (0.0, 0.0)
    # 1 km along +Y (bearing 0, north): latitude moves 1/6371 rad
    lat, lng = odometry_geo_point(0.0, 1000.0)
    assert lat == pytest.approx(math.degrees(1 / 6371), rel=1e-9)
    assert lng == pytest.approx(0.0, abs=1e-12)
    # 1 km along +X (bearing 90°, east): longitude moves, latitude doesn't
    lat, lng = odometry_geo_point(1000.0, 0.0)
    assert lat == pytest.approx(0.0, abs=1e-12)
    assert lng == pytest.approx(math.degrees(1 / 6371), rel=1e-9)


def test_odometry_reads_the_bases_frame_site_not_its_joints(sim):
    def build(spec):
        # no x/y/yaw joints: a cart on one world-X slide, its frame's +Y along world +X
        cart = spec.worldbody.add_body(name="cart", pos=[0, 0, 0.5])
        cart.add_joint(name="cart/rail", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
        cart.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05], contype=0, conaffinity=0)
        cart.add_site(name="cart/viam_frame", quat=[math.cos(-math.pi / 4), 0, 0, math.sin(-math.pi / 4)])

    sim.set_contribution("cart", Contribution(build=build))
    sensor = OdometryHandle(sim, "odometry", {"base": "cart"})
    sim.data.qvel[sim.model.joint("cart/rail").dofadr[0]] = 0.4
    sim.advance(0.5)
    reading = sensor.read()
    assert (reading.lateral, reading.forward, reading.yaw_rate) == pytest.approx((0.0, 0.4, 0.0), abs=1e-3)
    assert (reading.x, reading.y, reading.yaw) == pytest.approx((0.0, 0.2, 0.0), abs=1e-3)


def test_exact_odometry_tracks_a_wheel_driven_rover(sim):
    rover = BaseHandle(sim, "rover", {"asset": "viam_rover", "drive": "wheels"})
    sensor = odom(sim)
    finish(sim, rover.move_straight(0.5, 0.2)).result()
    finish(sim, rover.spin(math.radians(90), math.radians(90))).result()
    rover.set_velocity(0.2, math.radians(30))
    sim.advance(1.5)
    rover.stop()
    sim.advance(0.5)
    reading = sensor.read()
    x, y, yaw = frame_pose(sim)  # the rover spawned at the world origin, facing +Y
    assert (reading.x, reading.y) == pytest.approx((x, y), abs=0.005)
    assert reading.yaw == pytest.approx(yaw, abs=math.radians(0.5))
