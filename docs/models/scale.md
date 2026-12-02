# Model viam-labs:mujoco-sim:scale

A platform scale, served as a sensor. It weighs what presses on the platform:
the normal contact forces, filtered.

## Configuration

```json
{
  "name": "scale",
  "api": "rdk:component:sensor",
  "model": "viam-labs:mujoco-sim:scale",
  "frame": {
    "parent": "world",
    "translation": { "x": 0, "y": 550, "z": 450 },
    "geometry": { "type": "box", "x": 350, "y": 350, "z": 450, "translation": { "x": 0, "y": 0, "z": -225 } }
  },
  "attributes": { "world": "sim-world", "size_m": [0.35, 0.35, 0.45] }
}
```

The frame, parent `world`, is the centre of the platform's top face; the
platform is a box of `size_m` below it.

Give the frame that box as its `geometry` (`size_m` in mm, centred half its
height below the frame), or Viam's motion planner can't see the scale: RDK
never asks a sensor for its geometries, so the scale's `GetGeometries` is never
called. When the frame has no geometry the module logs the one to paste. The
Viam app's 3D scene shows the platform through the
[world state store](world_state.md).

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `size_m` | [x, y, z] | Yes | | The platform box, meters. |
| `color` | [r, g, b] | No | `[0.6, 0.6, 0.62]` | 0 to 1. |

## Supported API

| Method | Notes |
|---|---|
| `GetReadings` | `weight_kg` (minus the tare) and `stable` (the weight moved less than 5 g over the last 0.3 s). The weight is filtered with a 0.1 s time constant, so a parcel reads stable about a second after it lands. |
| `DoCommand` | `{"command": "tare"}` sets the tare to the current weight and returns `{"tare_kg"}`. A world `reset` restarts the filter and keeps the tare. |
| `GetGeometries` | The platform box. viam-server never calls it on a sensor; the world state store publishes it. |
