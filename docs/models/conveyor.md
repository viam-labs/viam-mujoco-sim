# Model viam-labs:mujoco-sim:conveyor

A belt conveyor, served as a motor. Parcels ride on the belt by friction, so
they speed up, slip, pile up against an obstacle and collide as they would on a
real belt.

## Configuration

```json
{
  "name": "belt",
  "api": "rdk:component:motor",
  "model": "viam-labs:mujoco-sim:conveyor",
  "frame": {
    "parent": "world",
    "translation": { "x": 600, "y": 0, "z": 450 },
    "geometry": { "type": "box", "x": 400, "y": 2000, "z": 450, "translation": { "x": 0, "y": 0, "z": -225 } }
  },
  "attributes": { "world": "sim-world", "length_m": 2.0, "width_m": 0.4 }
}
```

The frame is required, with parent `world`: it is the centre of the belt's top
surface, so `translation.z` is the belt's height. +Y is the direction of travel
at positive power. The infeed is the belt's −Y end and the outfeed its +Y end.
Legs reach down to the floor.

Give the frame a `geometry` box, or Viam's motion planner can't see the
conveyor: RDK (checked on v1.15) asks only arms, bases, cameras, gantries,
generics and grippers for their geometries, never a motor, so the conveyor's
`GetGeometries` is never called. The box runs from the floor to the belt's
top: `width_m` × `length_m` × the frame's `z`, in mm, centred `z`/2 below the
frame. Leave the rails out of it: a box up to the rail tops would enclose the
parcels on the belt, and every lift would start in collision. When the frame
has no geometry the module logs the one to paste. The Viam app's 3D scene
shows the exact shapes, rails included, through the
[world state store](world_state.md).

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `length_m` | float | Yes | | Belt length, along +Y. |
| `width_m` | float | Yes | | Belt width. |
| `roller_diameter_m` | float | No | `0.05` | Converts RPM to belt speed: RPM × π × diameter / 60 m/s. |
| `max_speed_mps` | float | No | `0.5` | Belt speed at power 1, and the cap for `SetRPM` and `GoFor`. |
| `friction` | float | No | `1.0` | The belt's sliding friction; it wins over the parcels'. |
| `rails_m` | float | No | `0.04` | Side-rail height above the belt; `0` for none. |
| `color` | [r, g, b] | No | `[0.25, 0.27, 0.3]` | The frame's colour, 0 to 1. |

## Supported API

| Method | Notes |
|---|---|
| `SetPower` | Belt speed = power × `max_speed_mps`, until told otherwise. |
| `SetRPM` | Runs at that speed until told otherwise. |
| `GoFor` | Runs until the belt has travelled that many roller revolutions (π × diameter each), then stops; returns when done. The sign of RPM × revolutions picks the direction. |
| `GoTo` | `GoFor` the difference from the current position. |
| `GetPosition` | Belt travel in roller revolutions since the last `ResetZeroPosition`. |
| `ResetZeroPosition` | As RDK's encoded motors: the position reads −offset afterwards. |
| `Stop`, `IsPowered`, `IsMoving`, `GetProperties` | `IsPowered` reports the commanded speed as a fraction of `max_speed_mps`; `position_reporting` is true. |
| `GetGeometries` | A box from the floor to the belt's top, and a box per rail, in the conveyor's frame. viam-server never calls it on a motor; the world state store publishes these boxes. |

Speed changes ramp at 2 m/s², so parcels aren't flung. `Stop`, a new command, a
world `reset` or a reconfigure ends a `GoFor`/`GoTo` with an error. A world
`reset` stops the belt and zeroes its position.

The belt is a thin box on a slide joint, 5 cm longer than the conveyor; each
time it passes 5 cm it shifts back by 5 cm, so it can run forever. It overhangs
each end by up to 5 cm, outside the planner's box. It touches only props and
parcels: static geometry can't stall it, and arms meet the frame under it instead. A parcel held still on
a moving belt (against a stop, say) stays within about 0.6 mm, and a held pile
slows the belt slightly.
