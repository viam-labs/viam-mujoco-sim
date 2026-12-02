# Model viam-labs:mujoco-sim:spawner

Feeds box parcels onto a conveyor, served as a sensor. It also answers
[`viam:workcell-components`](https://app.viam.com/module/viam/workcell-components)
`box-detect`'s readings and commands, so code written for that infeed runs here.

## Configuration

```json
{
  "name": "feed",
  "api": "rdk:component:sensor",
  "model": "viam-labs:mujoco-sim:spawner",
  "attributes": {
    "world": "sim-world",
    "conveyor": "belt",
    "interval_s": 5,
    "classes": [
      { "name": "small", "weight": 2, "size_m": [0.1, 0.15], "mass_kg": [0.4, 0.8] },
      {
        "name": "large",
        "size_m": [[0.22, 0.3], [0.18, 0.24], [0.14, 0.2]],
        "mass_kg": [2.5, 3.0],
        "color": { "min": [0.55, 0.4, 0.25], "max": [0.8, 0.62, 0.42] }
      }
    ],
    "despawn": [{ "center": [0.6, 1.5, 0.25], "size": [1.0, 1.0, 0.5] }]
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `conveyor` | string | Yes | | The `viam-labs:mujoco-sim:conveyor` it feeds. |
| `classes` | list | Yes | | Parcel classes, at least one; see below. |
| `interval_s` | float | No | `4` | Sim seconds between parcels. |
| `pool_size` | int | No | `12` | The most parcels live at once. |
| `seed` | int | No | random | The same seed gives the same parcels, again after a world `reset`. |
| `start_paused` | bool | No | `false` | Wait for `resume`. |
| `despawn` | list | No | `[]` | Boxes in world coordinates, `{"center": [x, y, z], "size": [x, y, z]}` in meters, such as a chute past the outfeed. A parcel whose centre enters one returns to the pool, as does one that falls below z = −0.5 m. |

Each class:

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `name` | string | Yes | | Reported as the parcel's `class`. |
| `weight` | float | No | `1` | Relative chance of this class. |
| `size_m` | [low, high] or [[low, high] × 3] | Yes | | Box size in meters: one range for every side, or one per axis (x across the belt, y along it, z up). |
| `mass_kg` | [low, high] | Yes | | Mass range. |
| `color` | [r, g, b] or `{"min": [r, g, b], "max": [r, g, b]}` | No | `[0.6, 0.45, 0.3]` | A colour, or a range per channel. |
| `friction` | float | No | `1` | Sliding friction. |

Every `interval_s` of sim time (unless paused) the spawner picks a class by
weight, draws the parcel's size, mass and colour from its ranges, and puts it at
rest on the conveyor's infeed spot: at the −Y end, centred across the belt,
turned up to 10°. While a parcel is on the spot the spawn waits. A class whose
largest parcel is as wide as the belt (between the rails) or runs past the
belt's far end from the spot is never spawned: the spawner logs an error naming
the class and both sizes, once, and skips it. With every
parcel of the pool live (on the belt, in a bin, on the scale or in the gripper)
the spawn is skipped and `pool_exhausted` is true. Spawning doesn't rebuild the
scene: the pool's bodies are built once, parked below the floor, out of sight
of cameras and rays, and resized in place. A parked parcel never collides.

Live parcels keep their pose, size and mass across config edits of other
components. Reconfiguring the world, the conveyor or the spawner rebuilds the
spawner, which returns them all to the pool. A world `reset` does too, and restarts the timer and the random stream.
Parcels appear in the [world state store](world_state.md).

## Supported API

| Method | Notes |
|---|---|
| `GetReadings` | `spawned` (since the last reset), `active` (live parcels), `paused`, `pool_exhausted`, `seconds_until_next`; and `box-detect`'s `enabled` (not paused), `box_present` (a parcel on the infeed spot) and `interval_seconds`. |

## DoCommand

| Command | Returns |
|---|---|
| `{"command": "spawn"}` | `{"spawned": name}` now, whatever the timer says; or `{"spawned": null, "reason": "infeed occupied" \| "pool exhausted" \| "class <name> does not fit the conveyor"}`. `"force": true` spawns onto an occupied spot. |
| `{"command": "pause"}` / `{"command": "resume"}` | `{"paused": bool}` |
| `{"command": "clear"}` | `{"cleared": n}`: every live parcel back to the pool. |
| `{"command": "get_parcels"}` | `{"parcels": [{name, class, pose: {position, orientation_wxyz}, size, mass_kg}]}`: world pose in meters, full size in meters. |
| `{"take": true}` | `{"taken": bool}`: `box-detect`'s; the parcel on the infeed spot returns to the pool. |
| `{"reset": true}` | `box-detect`'s; spawns one now, as `spawn`. |
