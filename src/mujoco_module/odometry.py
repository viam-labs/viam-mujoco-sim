"""Wheel odometry for a viam-labs:mujoco-sim:base.

Truth is the velocity of the base's viam_frame site in its own axes, so it
works whatever joints carry the base (see BaseHandle). Optional,
deterministic errors are applied the way a wheel encoder makes them: the true
motion is split into the left and right wheels' travel, each wheel's count is
made slightly wrong, and the counts are turned back into motion with a track
width that is slightly wrong (Borenstein and Feng's systematic odometry
errors). A gyro-like heading bias can be added on top. The erred velocities
are dead-reckoned on the sim thread every physics step, so readings don't
depend on how often a client polls.

Odometry frame: origin at the base's pose when odometry was last zeroed,
+Y forward at that pose, +X right, yaw counter-clockwise.
"""

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .handles import VIAM_FRAME_SITE
from .sim import Contribution, SimManager

# kellydunn/golang-geo's radius, which RDK's wheeled-odometry uses.
EARTH_RADIUS_KM = 6371.0


def odometry_geo_point(x_m: float, y_m: float) -> tuple[float, float]:
    """(latitude, longitude) in degrees of the point x_m east and y_m north of
    (0, 0), as RDK's wheeled-odometry computes it with golang-geo's
    PointAtDistanceAndBearing (distance in km, bearing clockwise from +Y)."""
    angular = math.hypot(x_m, y_m) / 1000.0 / EARTH_RADIUS_KM
    bearing = math.atan2(x_m, y_m)
    lat = math.asin(math.sin(angular) * math.cos(bearing))
    lng = math.atan2(math.sin(bearing) * math.sin(angular), math.cos(angular))
    return math.degrees(lat), math.degrees(lng)


@dataclass(frozen=True)
class OdometryReading:
    x: float  # m, odometry frame
    y: float  # m
    yaw: float  # rad, counter-clockwise, unwrapped
    lateral: float  # m/s, body frame +X (right), drifted
    forward: float  # m/s, body frame +Y, drifted
    yaw_rate: float  # rad/s, drifted


class OdometryHandle:
    def __init__(self, sim: SimManager, name: str, attrs: dict[str, Any]) -> None:
        self._sim = sim
        self.name = name
        self.base = str(attrs["base"])
        self._scale = 1.0 + float(attrs.get("linear_scale_error", 0.0))
        self._mismatch = float(attrs.get("wheel_mismatch", 0.0))
        self._turn_scale = 1.0 + float(attrs.get("track_scale_error", 0.0))
        self._bias = math.radians(float(attrs.get("heading_drift_dps", 0.0)))
        track = attrs.get("track_m")
        self._track_attr = float(track) if track is not None else None
        self._zero()
        self._site: int | None = None
        self._ids_generation = -1
        self._callback_key = f"odom:{name}"
        # No geometry: the contribution is only for init, the reset hook (costs a rebuild on add/close).
        sim.set_contribution(
            name, Contribution(build=lambda _spec: None, init=lambda _m, _d: self._zero())
        )
        sim.run(lambda: sim.step_callbacks.__setitem__(self._callback_key, self._on_step))

    def close(self) -> None:
        self._sim.run(lambda: self._sim.step_callbacks.pop(self._callback_key, None))
        self._sim.remove_contribution(self.name)

    def reset_odometry(self) -> None:
        self._sim.run(self._zero)

    def read(self) -> OdometryReading:
        def snapshot() -> OdometryReading:
            self._sim.require_world()
            if self._truth() is None:
                raise RuntimeError(
                    f"movement sensor {self.name!r}: base {self.base!r} is not in the "
                    "scene; configure that viam-labs:mujoco-sim:base"
                )
            if self._mismatch and self._track() is None:
                raise RuntimeError(
                    f"movement sensor {self.name!r}: wheel_mismatch needs the track width; "
                    f"base {self.base!r} isn't a viam-labs:mujoco-sim:base, so set track_m"
                )
            return OdometryReading(
                self._x, self._y, self._yaw, self._lateral, self._forward, self._yaw_rate
            )

        return self._sim.run(snapshot)

    # -- sim thread ------------------------------------------------------

    def _zero(self) -> None:
        self._x = self._y = self._yaw = 0.0
        self._lateral = self._forward = self._yaw_rate = 0.0

    def _site_now(self) -> int | None:
        model = self._sim.model
        if model is None:
            return None
        if self._ids_generation != self._sim.generation:
            self._ids_generation = self._sim.generation
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{self.base}/{VIAM_FRAME_SITE}")
            self._site = site if site >= 0 else None
        return self._site

    def _truth(self) -> tuple[float, float, float] | None:
        """True (lateral, forward, yaw rate) of the base, body frame."""
        site = self._site_now()
        if site is None or self._sim.data is None:
            return None
        velocity = np.zeros(6)  # angular, then linear
        mujoco.mj_objectVelocity(
            self._sim.model, self._sim.data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 1
        )
        return float(velocity[3]), float(velocity[4]), float(velocity[2])

    def _track(self) -> float | None:
        """The track width odometry assumes: track_m, else the base's inferred one."""
        if self._track_attr is not None:
            return self._track_attr
        base = self._sim.bases.get(self.base)
        return float(base.base.track) if base is not None else None

    def _wheel_errors(self, forward: float, yaw_rate: float) -> tuple[float, float]:
        """(forward speed, yaw rate) as wheel odometry reports a true one: each
        wheel's travel is counted (1 + linear_scale_error) long, the right one
        (1 + wheel_mismatch / 2) and the left (1 - wheel_mismatch / 2) times that,
        and turns come out (1 + track_scale_error) times the counted ones, as when
        the real track width is that much off the one odometry assumes."""
        track = self._track() if self._mismatch else None
        track = track or 1.0  # without a mismatch the track width cancels out
        left = (forward - yaw_rate * track / 2) * self._scale * (1.0 - self._mismatch / 2)
        right = (forward + yaw_rate * track / 2) * self._scale * (1.0 + self._mismatch / 2)
        return (left + right) / 2, (right - left) / track * self._turn_scale

    def _on_step(self, dt: float) -> None:
        truth = self._truth()
        if truth is None:
            return  # base not in the scene; resume when it is
        lateral, forward, yaw_rate = truth
        self._lateral = lateral * self._scale  # sideways travel (swerve): scaled only
        self._forward, yaw_rate = self._wheel_errors(forward, yaw_rate)
        self._yaw_rate = yaw_rate + self._bias
        self._yaw += self._yaw_rate * dt
        c, s = math.cos(self._yaw), math.sin(self._yaw)
        self._x += (self._lateral * c - self._forward * s) * dt
        self._y += (self._lateral * s + self._forward * c) * dt
