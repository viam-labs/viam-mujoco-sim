# Model viam-labs:mujoco-sim:obstacle

A fixed box, sphere, capsule or mesh, such as a table, wall, bin or fixture. Its
shape is the frame's `geometry` or a `mesh`. RDK puts the shape in the frame
system, so Viam's motion planner avoids the same shape MuJoCo simulates:
configure it once.

## Configuration

```json
{
  "name": "table",
  "api": "rdk:component:generic",
  "model": "viam-labs:mujoco-sim:obstacle",
  "frame": {
    "parent": "world",
    "translation": { "x": 400, "y": 0, "z": 0 },
    "geometry": { "type": "box", "x": 600, "y": 800, "z": 20,
                  "translation": { "x": 0, "y": 0, "z": -10 } }
  },
  "attributes": { "world": "sim-world", "color": [0.6, 0.5, 0.4] }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `color` | [r, g, b] | No | `[0.7, 0.7, 0.7]` | RGB, 0 to 1. |
| `static_friction` | float | No | `1.0` | Sliding friction, non-negative. |
| `texture` | string | No | | A `.png` or `.jpg` image on each face, as for props. Cameras see it; the 3D viewer uses `color`. |
| `mesh` | string | No | | A mesh file (STL, OBJ or PLY) instead of `frame.geometry`: a path, an assets-relative path or an https URL. |
| `scale` | float or [x, y, z] | No | `1` | Scales the mesh vertices. Mesh only. |
| `threshold` | float | No | `0.05` | CoACD concavity threshold, 0.01 to 1; lower gives more, tighter pieces and a slower first load. Mesh only. |

The frame's `parent` must be `world`, and it needs a `geometry` or a `mesh`, not
both. A geometry is `box` (`x`,
`y`, `z` in mm), `sphere` (`r`) or `capsule` (`r`, and `l` tip to tip along the
geometry's Z; `l` must be at least `2r`). The geometry's `translation` and
`orientation` offset it within the frame. Obstacles never move, and `reset`
leaves them where they are.

**Mesh obstacles.** Set `mesh` instead of `frame.geometry` (not both). The module
splits the mesh into convex pieces with CoACD; MuJoCo collides those pieces, and
the obstacle returns the same pieces from `GetGeometries`, which RDK uses when
the frame has no geometry. The planner sees them as `<name>:piece0`,
`<name>:piece1`, …. Needs a viam-server that builds a model from several
geometries (v1.14 or later); older versions plan against piece 0 only. The
bundled bin is about a dozen pieces, so the planner sees `bin:piece0`, `bin:piece1`, … The
mesh's origin is the frame's origin; the bin's is the centre of its underside.

```json
{
  "name": "bin",
  "api": "rdk:component:generic",
  "model": "viam-labs:mujoco-sim:obstacle",
  "frame": { "parent": "world", "translation": { "x": 320, "y": -220, "z": 0 } },
  "attributes": { "world": "sim-world", "mesh": "meshes/bin.stl", "color": [0.3, 0.5, 0.8] }
}
```

Use a capsule or box for round posts: Viam's geometry API has no cylinder yet
([viamrobotics/api#894](https://github.com/viamrobotics/api/pull/894)), and
viam-server can't pass a `cylinder` frame geometry to a module.

A goal inside an obstacle is refused at planning time. A path that only grazes
one can still fail in the sim: MuJoCo collides the arm links with the
planner's own shapes (see [Collision shapes](arm.md#collision-shapes)), but the
visual meshes and the gripper differ from them, and the Lite6 kinematics give
the gripper no geometry at all. The arm then stops short of its goal (`did not
converge on final waypoint`). For moves past obstacles, pass a collision
buffer to the motion service:

```python
await motion.move(component_name="pick-gripper", destination=goal,
                  extra={"collision_buffer_mm": 20})
```

The buffer applies to every obstacle, so leave it off for the final approach
onto a surface, such as placing into the bin. To have the planner see the gripper
itself: a gripper in its arm's own file (`lite6_gripper`) needs a frame
geometry (the gripper table lists it), while a gripper from its own file
serves its shape. This box covers the Lite6 gripper from the fingertips back
to the flange:

```json
"frame": {
  "parent": "pick-arm",
  "translation": { "x": 0, "y": 0, "z": 81.1 },
  "geometry": { "type": "box", "x": 78, "y": 78, "z": 70,
                "translation": { "x": 0, "y": 0, "z": -35 } }
}
```

## Supported API

| Method | Notes |
|---|---|
| `GetGeometries` | The frame geometry, or one PLY per convex piece labelled `piece<i>`. |
