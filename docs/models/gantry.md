# Model viam-labs:mujoco-sim:gantry

An XYZ Cartesian gantry: a bridge rides two side beams along x, a carriage
rides the bridge along y, and a column hangs from the carriage and moves
down. The module generates its MuJoCo model and its Viam kinematics from the
travel, posts and beams included, so the motion service plans it like an arm
and the 3D scene shows it. A gripper, camera or force-torque sensor mounts
on its column as it would on an arm's end effector.

## Configuration

```json
{
  "name": "gantry",
  "api": "rdk:component:gantry",
  "model": "viam-labs:mujoco-sim:gantry",
  "frame": { "parent": "world", "translation": { "x": -500, "y": -400, "z": 1050 } },
  "attributes": { "world": "sim-world", "lengths_mm": [1000, 800, 500], "max_speed_mm_s": 500 }
}
```

The frame is the tool point with every axis at 0: the near corner of the
travel (least x and y) with the column fully raised. Its parent must be
`world`, it can't be rotated yet, and its `z` must leave the column 100 mm
above the floor at full travel (at least `lengths_mm` z + 100). Positions are
mm from there, each from 0 to its length; **z grows downward**. Four posts
stand at the corners, 100 mm outside the travel, from the floor up to the
side beams.

The tool frame points down (orientation vector (0, 0, -1), theta 0), so a
gripper uses the frame it would use on an arm (the ePick: `"translation":
{"z": 130}`) with `"mount"` set to the gantry:

```json
{
  "name": "cup",
  "api": "rdk:component:gripper",
  "model": "viam-labs:mujoco-sim:gripper",
  "frame": {
    "parent": "gantry",
    "translation": { "x": 0, "y": 0, "z": 130 }
  },
  "attributes": { "world": "sim-world", "mount": "gantry", "asset": "robotiq_epick" }
}
```

The tool can't turn: a motion-service goal for something on the gantry must
point straight down, or no plan reaches it.

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `lengths_mm` | [x, y, z] | Yes | | Each axis's travel in mm. |
| `max_speed_mm_s` | float | No | `500` | Each axis's top speed. |
| `max_accel_mm_s2` | float | No | `2000` | Each axis's acceleration. |
| `move_timeout_sec` | float | No | `30` | How long a move may take to settle, after its path ends, before it fails. |

## Supported API

| Method | Notes |
|---|---|
| `GetPosition` | [x, y, z] mm. |
| `MoveToPosition` | A straight line: every axis arrives at once, none faster than its speed (`speeds_mm_per_sec`, capped at `max_speed_mm_s`; `max_speed_mm_s` when empty, as the motion service sends, which RDK logs as "speedMmPerSec is nil") or `max_accel_mm_s2`. Returns once within 1 mm and still. A position outside the travel fails before anything moves. A newer move or `Stop` makes it fail as superseded. |
| `GetLengths` | `lengths_mm`. |
| `Home` | True at once: the sim always knows where the axes are. |
| `Stop` | Holds where it is. |
| `IsMoving` | True while a `MoveToPosition` is running. |
| `GetKinematics` | The generated kinematics: three prismatic joints and the structure's boxes. |
