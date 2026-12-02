# Model viam-labs:mujoco-sim:imu

An inertial measurement unit: orientation, angular velocity and linear
acceleration, from MuJoCo's gyro and accelerometer at the sensor's frame.
Readings are exact unless you add noise.

## Configuration

```json
{
  "name": "torso-imu",
  "api": "rdk:component:movement_sensor",
  "model": "viam-labs:mujoco-sim:imu",
  "frame": {
    "parent": "husky",
    "translation": { "x": 0, "y": 0, "z": 300 }
  },
  "attributes": {
    "world": "sim-world",
    "gyro_noise_dps": 0.05,
    "accel_noise_mps2": 0.02,
    "seed": 1
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `orientation_noise_deg` | float | No | `0` | Each orientation is turned by a random rotation of about this many degrees (the standard deviation). |
| `gyro_noise_dps` | float | No | `0` | Angular-velocity noise, a standard deviation in degrees per second on each axis. |
| `gyro_bias_dps` | [x, y, z] | No | `[0, 0, 0]` | A constant angular-velocity offset, degrees per second. |
| `accel_noise_mps2` | float | No | `0` | Acceleration noise, a standard deviation in m/s² on each axis. |
| `accel_bias_mps2` | [x, y, z] | No | `[0, 0, 0]` | A constant acceleration offset, m/s². |
| `seed` | int | No | `0` | Seeds the noise, so a run repeats; 0 or more. |
| `position`, `orientation_wxyz`, `orientation_rpy_deg` | | No | `[0, 0, 0]`, identity | Placement used when no frame is set. |

The frame's `parent` is `world`, a mujoco-sim base or an arm (its end
effector), as for the LIDAR.

## Supported API

| Method | Notes |
|---|---|
| `GetOrientation` | The sensor frame's orientation in the world frame, as an orientation vector in degrees. |
| `GetAngularVelocity` | Degrees per second, in the sensor's frame. |
| `GetLinearAcceleration` | m/s² in the sensor's frame, including gravity as a real accelerometer reports it: about +9.81 on the axis pointing up when it is still. |
| `GetReadings` | All three, from one physics step. |
| `GetProperties` | Orientation, angular velocity and linear acceleration. |
| `GetPosition`, `GetLinearVelocity`, `GetCompassHeading` | Not supported. |

Readings error until the frame's parent is in the scene.
