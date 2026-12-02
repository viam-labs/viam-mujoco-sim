# Model viam-labs:mujoco-sim:world_state

A world state store that publishes every movable (non-fixed) prop and every
live [spawner](spawner.md) parcel with its live pose
and shape, plus every [scene](scene.md)'s free bodies, so they show up and move in the Viam app's 3D scene viewer. It also
publishes the exact shapes of every [conveyor](conveyor.md)
(body and rails) and [scale](scale.md) platform: RDK
never asks a motor or sensor for its geometries, so they can't reach the viewer
through the frame system. Obstacles, arms and bases already appear through the
frame system. The world state store doesn't feed the motion service.

## Configuration

```json
{
  "name": "world-state",
  "api": "rdk:service:world_state_store",
  "model": "viam-labs:mujoco-sim:world_state",
  "attributes": { "world": "sim-world" }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |

## Supported API

| Method | Notes |
|---|---|
| `ListUUIDs` | One per movable prop and per conveyor or scale box, stable across restarts, and one per live parcel, new on every spawn. |
| `GetTransform` | The pose in `world` (mm, degrees) of the prop, the parcel or the conveyor or scale box's centre, its shape and `metadata.color` (0–255). |
| `StreamTransformChanges` | An ADDED event per prop and parcel, then, checked every 0.1 s, UPDATED events for those that moved more than 1 mm or 0.5°, ADDED for new parcels, conveyors and scales, and REMOVED for parcels back in their pool and conveyors and scales closed or removed. |

Cylinder props are sent as meshes, since the geometry API has no cylinder.
