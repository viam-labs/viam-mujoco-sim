# Model viam-labs:mujoco-sim:scene

Attaches a MuJoCo MJCF scene file (a room, a cell, a
[Menagerie](https://github.com/google-deepmind/mujoco_menagerie) scene) into the
world, placed by its frame. Cameras and physics see all of it, Viam's motion
planner sees its fixed geometry, and its free bodies become props the world's
prop commands move.

## Configuration

```json
{
  "name": "workbench",
  "api": "rdk:component:generic",
  "model": "viam-labs:mujoco-sim:scene",
  "frame": { "parent": "world", "translation": { "x": 0, "y": 0, "z": 0 } },
  "attributes": { "world": "sim-world", "mjcf": "scenes/workbench.xml" }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `mjcf` | string | Yes | | The scene's `.xml` file: an absolute path, or a path relative to the module's `assets/` (the module bundles `scenes/workbench.xml`). Meshes and textures load relative to the file, as MuJoCo resolves them. |

The frame's `parent` must be `world`, and it must have no `geometry` (RDK would
plan against it instead of the scene). Its pose places the file's world origin.

What comes from the file:

- **Everything in its worldbody**: bodies, geoms, lights, and the materials,
  textures and skybox they use. Every name gets the prefix `<name>/`
  (`workbench/wall`). The world keeps its own `<option>`, `<size>`
  and `<visual>` settings; the file's own angle units still apply to it.
  Keyframes are dropped.
- **Lights and sky**: a file with any light turns off the world's default sun
  (unless the world sets `lighting.keep_default_light`; lights listed in
  `lighting.lights` stay). A file's skybox replaces the world's
  `lighting.skybox` (logged); with two such files, the first attached wins.
- **The floor**: a colliding plane directly in the file's worldbody replaces the world's
  floor, and the world's `floor_texture` is then ignored (logged). A plane on
  a body, such as a wall, doesn't.
- **Free bodies** become props named `<name>/<body>`
  (`workbench/block_a`): `set_prop_pose`, `get_prop_pose` and `park_props`
  move them, `reset` returns them to the file's pose, and the
  [world state store](world_state.md) shows them in the
  3D scene. They grip and ride conveyors like config props. Every free body
  needs a name.
- **Passive joints** (hinge, slide, ball) simulate, with nothing driving
  them.

The motion planner gets every colliding geom of the fixed and jointed bodies,
at the file's starting pose: boxes, spheres and capsules as they are, cylinders
and meshes as convex meshes, ellipsoids as a box around them. Visual-only geoms
(`contype` and `conaffinity` 0), planes and height fields are left out.

A scene file can't have actuators, tendons, equality constraints, flexes,
skins, plugins or mocap bodies: robots come from the arm, gripper and base
components.

[`examples/pick/scene-pick.json`](../../examples/pick/scene-pick.json) is a Lite6 picking the workbench blocks into the bin. Its `bench-sensors` component serves the workbench's own sensors: the platform's load drops by ~0.29 N as each block is lifted ([sensor](sensor.md)).
