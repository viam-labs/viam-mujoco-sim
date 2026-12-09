# Model viam-labs:mujoco-sim:movement_sensor

Wheel odometry for a mujoco-sim base, like RDK's `wheeled-odometry`. It reads
the base's motion (its frame's velocity) from the sim and dead-reckons a pose
every physics step, so readings don't depend on how often you poll. It is
exact unless you add errors, in either drive mode.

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
| `linear_scale_error` | float | No | `0` | Each wheel's travel is counted × (1 + e), as when the wheels are a little bigger or smaller than odometry assumes. `0.01` reads distances and turns 1% long. Greater than -1. |
| `wheel_mismatch` | float | No | `0` | The right wheel counts × (1 + e/2) and the left × (1 − e/2), as when the two wheels differ in size. A straight drive reads as a gentle curve: `0.001` curves left. Between -1 and 1. Needs the track width (below). |
| `track_scale_error` | float | No | `0` | The base's effective track width is (1 + e) × the one odometry assumes, so every turn reads × (1 + e): `-0.01` reads turns 1% short. Straights are unaffected. Greater than -1. |
| `track_m` | float | No | The base's | The track width odometry assumes, in meters. Defaults to the one the base inferred from its file; set it for a base that isn't a `viam-labs:mujoco-sim:base`. |
| `heading_drift_dps` | float | No | `0` | A constant yaw-rate bias in degrees per second, like a gyro's. It accumulates while parked too, so leave it out for wheel-only odometry. |

### How the errors are applied

The first three attributes are the systematic errors of real wheel odometry
(Borenstein and Feng, UMBmark, 1996). Every physics step the base's true
forward speed and yaw rate are split into the left and right wheels' travel
over the track width. Each wheel's count is erred, and the counts are turned
back into a forward speed and a yaw rate.

Wheel odometry errors therefore grow with distance driven and angle turned,
not with time. A parked base's odometry stays put. Driving a distance and then
backing it up the same way returns the odometry to its start exactly, as the
wheel counts undo themselves.

Sideways motion (a swerve base's) is only scaled by `linear_scale_error`.
`wheel_mismatch` is meant for differential-drive and Ackermann bases, which
have a left and a right wheel. A swerve base whose modules sit in one column
has no track width (the base uses 1 mm), so a mismatch there would read as a
large, fake yaw rate.

Plausible values for a wheeled indoor robot are `linear_scale_error` 0.01,
`wheel_mismatch` 0.001 and `track_scale_error` -0.01. Borenstein and Feng
measured wheel diameters 0.08% to 0.2% apart and an effective track about 1%
narrower than nominal. The 1% wheel-size error is a judgement: they name that
error but don't give a value.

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
