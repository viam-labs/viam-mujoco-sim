# Model viam-labs:mujoco-sim:movement_sensor

Wheel odometry for a mujoco-sim base, like RDK's `wheeled-odometry`. It reads
the base's motion (its frame's velocity) from the sim and dead-reckons a pose
every physics step, so readings don't depend on how often you poll. It is
exact unless you add drift, in either drive mode.

## Configuration

```json
{
  "name": "odometry",
  "api": "rdk:component:movement_sensor",
  "model": "viam-labs:mujoco-sim:movement_sensor",
  "attributes": {
    "world": "sim-world",
    "base": "rover"
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `base` | string | Yes | | The mujoco-sim base it rides on. |
| `linear_scale_error` | float | No | `0` | Reported speed is true speed × (1 + e), so `0.02` reads 2% long. Greater than -1. |
| `heading_drift_dps` | float | No | `0` | A constant yaw-rate bias in degrees per second, like a gyro's. It accumulates while parked too. |

Odometry starts at zero where the base is when the sensor starts, on a world
`reset`, or on `reset_odometry`: +Y is the base's forward there, +X its right,
yaw counter-clockwise. A config change restarts the sensor, so it zeroes too.

## Supported API

| Method | Notes |
|---|---|
| `GetLinearVelocity` | Body frame, m/s: `y` forward, `x` right. |
| `GetAngularVelocity` | `z`, degrees per second, counter-clockwise. |
| `GetOrientation` | Yaw only: orientation vector `(0, 0, 1)` with `theta` in degrees. |
| `GetCompassHeading` | Degrees clockwise from the starting heading. |
| `GetPosition` | Like `wheeled-odometry`: a point offset from latitude 0, longitude 0 by the odometry position (+Y north). Pass `extra: {"return_relative_pos_m": true}` for meters instead (`latitude` = y, `longitude` = x). Altitude is 0. |
| `GetReadings` | All of the above. |
| `GetProperties` | Everything except linear acceleration. |
| `GetLinearAcceleration` | Not supported. |

Readings error until the configured base is in the scene.

## DoCommand

`{"command": "reset_odometry"}` zeroes the pose.

For SLAM and navigation with nav-stack, see
[Mobile base, SLAM and navigation](../../examples/mobile-nav/README.md#mobile-base-slam-and-navigation).
