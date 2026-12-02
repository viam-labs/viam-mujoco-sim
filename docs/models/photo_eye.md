# Model viam-labs:mujoco-sim:photo_eye

A through-beam photo-eye, served as a sensor: one ray per physics step, so it
counts every parcel that passes.

## Configuration

```json
{
  "name": "eye",
  "api": "rdk:component:sensor",
  "model": "viam-labs:mujoco-sim:photo_eye",
  "frame": {
    "parent": "belt",
    "translation": { "x": -250, "y": -400, "z": 30 }
  },
  "attributes": { "world": "sim-world", "range_m": 0.5 }
}
```

The beam starts at the frame's origin and runs along its +X. The frame's
`parent` is `world` or another mujoco-sim component, and the eye never sees its
parent or anything attached below it. To look across a conveyor, frame it on the
conveyor, as above: the beam then passes through the belt's rails and the belt.
An eye framed on the world would see the rail.

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `range_m` | float | No | `2` | Beam length. |

## Supported API

| Method | Notes |
|---|---|
| `GetReadings` | `blocked` (something within range), `distance_m` (to the hit, or `range_m`), `count` (times the beam became blocked since configure or reset). |
| `DoCommand` | `{"command": "reset"}` zeroes `count`; so does a world `reset`. |
