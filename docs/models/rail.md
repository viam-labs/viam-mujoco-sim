# Model viam-labs:mujoco-sim:rail

A one-axis floor rail: a track on the floor and a carriage that slides along
it, an arm (or anything else) standing on the carriage's plate. The module
generates its MuJoCo model and its Viam kinematics from the travel, so the
motion service plans across the rail and the arm together, as a 7th axis,
and the 3D scene shows it. What mounts on the rail rides the carriage.
See [Machine tending on a rail](../../examples/rail-tending/README.md) for an arm on
one serving two machines, and how RDK runs plans across the two.

## Configuration

```json
{
  "name": "rail",
  "api": "rdk:component:gantry",
  "model": "viam-labs:mujoco-sim:rail",
  "frame": { "parent": "world", "translation": { "x": -1300, "y": 0, "z": 400 } },
  "attributes": { "world": "sim-world", "length_mm": 2600 }
}
```

The frame is the carriage plate's top centre at position 0. Its parent must
be `world`; its `z` is the plate's height above the floor, where the track
lies (at least 100 mm), and it may turn about z (a yaw) but not tilt. The
carriage travels along the frame's +x, from 0 to `length_mm`.

An arm stands on the plate with its frame parent set to the rail; it rides
the carriage:

```json
{
  "name": "arm",
  "api": "rdk:component:arm",
  "model": "viam-labs:mujoco-sim:arm",
  "frame": { "parent": "rail" },
  "attributes": { "world": "sim-world", "asset": "ur5e" }
}
```

Nothing on the rail collides: the arm rests on the plate without contact.

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `length_mm` | float | Yes | | The travel in mm. |
| `payload_kg` | float | No | `25` | What the carriage carries (a UR5e and a gripper), for the servo gains. |
| `max_speed_mm_s` | float | No | `500` | Top speed. |
| `max_accel_mm_s2` | float | No | `2000` | Acceleration. |
| `move_timeout_sec` | float | No | `30` | How long a move may take to settle, after its path ends, before it fails. |

## Supported API

| Method | Notes |
|---|---|
| `GetPosition` | [x] mm. |
| `MoveToPosition` | One position (and at most one speed), as the [gantry's](gantry.md): within its speed and `max_accel_mm_s2`, returns once within 1 mm and still; outside the travel fails before anything moves; a newer move or `Stop` makes it fail as superseded. |
| `GetLengths` | [`length_mm`]. |
| `Home` | True at once, without moving: the sim always knows where the carriage is. |
| `Stop` | Holds where it is. |
| `IsMoving` | True while a `MoveToPosition` is running. |
| `GetKinematics` | The generated kinematics: one prismatic joint, the track and the carriage. |
