# Model viam-labs:mujoco-sim:force_torque

A six-axis force-torque sensor at an arm's flange, like a wrist F/T sensor
between the arm and its gripper. It adds no length, mass or collision shape, so
the gripper and the arm's kinematics don't change. It measures what the tool
(the gripper, what it holds and what it touches) exerts on the flange, finger
and suction grippers alike.

## Configuration

```json
{
  "name": "wrist-ft",
  "api": "rdk:component:sensor",
  "model": "viam-labs:mujoco-sim:force_torque",
  "frame": { "parent": "pick-arm" },
  "attributes": {
    "world": "sim-world",
    "force_noise_n": 0.1,
    "torque_noise_nm": 0.005
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `filter_s` | float | No | `0.02` | Low-pass filter time constant in seconds. `0` reads each physics step's raw value. |
| `force_noise_n` | float | No | `0` | Force noise, a standard deviation in N on each axis. |
| `torque_noise_nm` | float | No | `0` | Torque noise, a standard deviation in N·m on each axis. |
| `seed` | int | No | `0` | Seeds the noise, so a run repeats; 0 or more. |

Set the frame's `parent` to a mujoco-sim arm, with no translation or
orientation: the sensor's frame is then the arm's end-effector frame, which is
where the frame system and 3D scene put it.

## Supported API

| Method | Notes |
|---|---|
| `GetReadings` | `force` `{x, y, z}` in N and `torque` `{x, y, z}` in N·m, in the arm's end-effector frame and about its origin, minus any tare; `tared`. A hanging gripper reads its weight along +Z, the direction out of the flange. |

Readings error until the arm is in the scene.

## DoCommand

| Command | Returns |
|---|---|
| `tare` | `{"tared": true}`; later readings subtract the current one (the gripper's own weight, say). Reconfiguring the arm restarts the sensor, so tare again after. |
| `untare` | `{"tared": false}` |
