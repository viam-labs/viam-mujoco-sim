# Model viam-labs:mujoco-sim:arm

A simulated arm, placed by its standard Viam frame. Two are bundled, both from
the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie);
any other arm works from its MJCF file and its Viam kinematics file, or from
its URDF alone (see [Your own arm](#your-own-arm)). The arm starts at its
MJCF's `home` keyframe (a URDF arm at all-zero joints). Joints are position
servos; moves are rate limited by `max_joint_deg_s`.

| `asset` | Arm | Home (degrees) | Kinematics |
|---|---|---|---|
| `lite6` | UFactory Lite6 with its wide gripper | `[0, 0, 90, 0, 90, 0]` | [viam-ufactory-xarm](https://github.com/viam-modules/viam-ufactory-xarm) |
| `ur5e` | Universal Robots UR5e, no gripper | `[-90, -90, 90, -90, -90, 0]` | [universal-robots](https://github.com/viam-modules/universal-robots) |
| `so101` | The Robot Studio SO-101 with its jaw (gripper asset `so101_gripper`); its end effector is the wrist's gripper mount, as on `devrel:so101:arm` | `[0, 0, 0, 0, 0]` | [so-101](https://github.com/viam-devrel/so-101) |

## Configuration

```json
{
  "name": "pick-arm",
  "api": "rdk:component:arm",
  "model": "viam-labs:mujoco-sim:arm",
  "frame": { "parent": "world" },
  "attributes": {
    "world": "sim-world",
    "asset": "lite6",
    "max_joint_deg_s": 30,
    "max_joint_deg_s2": 60
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `asset` | string | One of `asset`, `mjcf`, `robot` | | A bundled arm: `"lite6"`, `"ur5e"` or `"so101"`; with `robot`, a bundled limb: `"aloha_left"`, `"aloha_right"`, `"tiago_torso"`, `"tiago_arm_left"`, `"tiago_arm_right"` or `"tiago_head"`. Its defaults apply; any attribute below set in config wins. |
| `robot` | string | One of `asset`, `mjcf`, `robot` | | A [`viam-labs:mujoco-sim:robot`](robot.md) this arm is a limb of. The arm then drives `joints` in that robot's file and attaches no file of its own. |
| `mjcf` | string | One of `asset`, `mjcf` | | Your arm's MJCF (`.xml`) or URDF (`.urdf`) file: an absolute path, `~/...`, or a path relative to the module's `assets/`. See [From a URDF](#from-a-urdf). |
| `mesh_dir` | string | No | `meshes/` beside the file if it exists, else the file's folder | A `.urdf` `mjcf`'s meshes: absolute, `~`, or relative to the file. `package://` paths are looked up there by file name. |
| `max_joint_deg_s` | float | No | `180` | Per-joint velocity limit on the commanded target, reported by `dynamics_metadata`. |
| `max_joint_deg_s2` | float | No | | Per-joint acceleration limit, reported by `dynamics_metadata` for trajectory planning. |
| `move_timeout_sec` | float | No | `30` | How long a move waits to arrive before it fails. |
| `path_tolerance_delta_deg` | float | No | `0.5` | How close every joint must be for a move to count as arrived. |
| `is_moving_velocity_threshold_rad_s` | float | No | `0.01` | Joints must also be slower than this to count as arrived. |
| `robot_control_freq_hz` | float | No | `50` | Rate at which `MoveThroughJointPositions` pushes targets, up to 1000. |
| `path_max_step_deg` | float | No | `2.0` | Largest per-joint step between pushed targets, up to 30. |
| `kinematics_url` | string | No | the bundled arm's file; derived from an `.xml` `mjcf`; for a `.urdf`, the file pruned to `flange_link` | The arm's Viam kinematics file, served by `GetKinematics`; null or empty counts as unset: `.json` for SVA, `.urdf`, `.xml` or `.xacro` for URDF. `http(s)://`, `file://`, or a path like `mjcf`. Read when the arm is configured. |
| `joints` | [string] | No | inferred | The arm's MJCF joint names, base to flange. With derived kinematics it must be exactly the chain from the base to `flange_site`. |
| `flange_site` | string | No | `"attachment_site"` | The MJCF site at the flange, where Viam's kinematics chain ends. Not for a `.urdf`. |
| `flange_link` | string | With a `.urdf` that has several end links | the file's one end link | The URDF link at the flange. Only for a `.urdf`. |
| `home_keyframe` | string | No | `"home"` | The MJCF keyframe whose `ctrl` is the start pose; all zeros without one. |
| `home_joints` | float array | No | - | The start pose, one value per joint in chain order (radians; meters for a slide). Overrides `home_keyframe`. A URDF has no keyframes, so set this when its zero pose puts the tool into a table. |
| `base_offset` | pose | No | identity | From the arm's frame to the MJCF's world, for an MJCF whose base differs from its kinematics file. `{"translation": {"x", "y", "z"} mm, "orientation": {"o_x", "o_y", "o_z", "theta"} degrees}`. |
| `flange_offset` | pose | No | identity (`lite6`: 180° about Z) | From `flange_site` to Viam's end-effector frame, in the same form. |
| `collision` | string | No | `"kinematics"` with an SVA file that has geometries, else `"mesh"` (always `"mesh"` for derived kinematics) | What MuJoCo collides the arm links with; see [Collision shapes](#collision-shapes). |
| `planning_geometry` | string | No | `"shapes"` | Derived kinematics only (an `.xml` arm or a robot limb with no `kinematics_url`). `"shapes"`: a fitted box or capsule per link. `"mesh"`: the convex hulls of each link's MuJoCo collision geoms, so the planner and the 3D viewer see what MuJoCo collides. Needs `collision` `"mesh"`. See [Derived kinematics](#derived-kinematics). |
| `visual_models` | bool | No | `false` | Derived kinematics (an `.xml` arm or a robot limb), or a URDF, with no `kinematics_url`. Serve each link's visible geoms (a URDF's `<visual>`s) as a GLB through `Get3DModels`, for the 3D viewer. |
| `position` | [x, y, z] | No | `[0, 0, 0]` | Placement in meters, used when no frame is set. |
| `orientation_wxyz` | [w, x, y, z] | No | | Orientation, used when no frame is set. |
| `orientation_rpy_deg` | [r, p, y] | No | | Same as roll, pitch, yaw in degrees; `orientation_wxyz` wins if both are set. |
| `depth` | bool | No | `false` | `GetImages` also returns a `depth` image. |
| `depth_width` | int | No | half of `width` | Depth image and point cloud width in pixels. |
| `depth_height` | int | No | half of `height` | Depth image and point cloud height in pixels. |

The frame's `parent` is `world` or a base; see [Mounting on a base](#mounting-on-a-base).
An arm with `robot` is framed on its robot or on another arm of it; see
[Limbs](robot.md#limbs).

Joint values are degrees, and millimetres for a slide joint (TIAGo's torso
lift). A slide joint moves at up to 100 mm/s (fixed: `max_joint_deg_s` is for
hinges), counts as arrived within 1 mm and slower than 1 mm/s, and pushed
targets step at most 10 mm. The `*_radians` DoCommands stay SI: radians, and
metres for a slide.

## Mounting on a base

Frame the arm on a `viam-labs:mujoco-sim:base` to make a mobile manipulator.
The arm rides the base, and the frame's translation and orientation are its
offset from the base's frame (on the floor under the chassis, +Y forward).
The Husky's top plate is 383 mm up, so this puts a UR5e on it, 250 mm ahead
of the centre:

```json
{
  "name": "arm",
  "api": "rdk:component:arm",
  "model": "viam-labs:mujoco-sim:arm",
  "frame": { "parent": "husky", "translation": { "x": 0, "y": 250, "z": 385 } },
  "attributes": { "world": "sim-world", "asset": "ur5e" }
}
```

The base is a dependency of the arm: viam-server builds it first, and
rebuilds the arm (back at home) when the base is reconfigured.
`GetEndPosition` and `GetKinematics` stay in the arm's own frame wherever the
base drives. Use `drive: ideal` for a base that carries an arm: an arm move
leaves it within a millimetre of where it was. RDK doesn't follow the base
as it drives, so plan arm moves in the base's frame; see
[Mobile manipulation](../../examples/mobile-pick/README.md) and
[Things to know](../../README.md#things-to-know).

## Supported API

| Method | Notes |
|---|---|
| `GetJointPositions` | Degrees (mm for a slide joint). |
| `MoveToJointPositions` | Returns when the arm arrives, or fails after `move_timeout_sec`. |
| `MoveThroughJointPositions` | Pushes waypoints at `robot_control_freq_hz`; used by the motion service. With extra `{"waitAtEnd": false}` (as the motion service's teleop sends) it returns at once and the next move continues from the commanded pose. |
| `MoveThroughJointPositionsStreamed` | Follows timestamped points in sim time; each batch plays straight after the last. |
| `GetEndPosition` | Viam's end-effector frame (the flange with `flange_offset`) in the arm's frame, in mm. |
| `GetKinematics` | The `kinematics_url` file; for a `.urdf` `mjcf` without one, the URDF from its root to `flange_link` and its collision meshes; for an `.xml` `mjcf` without one, the derived SVA file. |
| `Get3DModels` | With `visual_models` (derived or URDF kinematics), a GLB of each link's visible geoms keyed by link id; else none. |
| `GetGeometries` | Unimplemented, so viam-server (RDK 1.15+) poses the served kinematics' geometry itself, labelled `<arm>:<link>` (none if the file has no geometry). |
| `IsMoving` | True while a `MoveToJointPositions` or `MoveThroughJointPositions` call is in flight. |
| `Stop` | Holds the current target, or the measured position if it interrupted a trajectory. |
| `MoveToPosition` | Not supported; use the motion service. |

## DoCommand

| Command | Fields | Returns |
|---|---|---|
| `dynamics_metadata` | | `{source, joint_names, max_velocity_rad_s, max_acceleration_rad_s2}` (m/s for a slide joint); the last only when `max_joint_deg_s2` is set. |
| `get_joint_positions_radians` | | `{values: [radians (m for a slide), one per joint]}` |
| `set_joint_targets_radians` | `values`: radians (m for a slide), one per joint | `{"accepted": true}`; latches the target and returns at once. |

## Your own arm

Give the arm `mjcf` instead of `asset`. With an MJCF and no `kinematics_url`,
the module derives the arm's Viam kinematics from the file. They match the sim
exactly, so a MuJoCo Menagerie arm works as it comes (`franka_emika_panda/panda_nohand.xml`
needs nothing else). Everything else is read from the file, and from
`kinematics_url` if you give one. An arm described by a URDF needs only the
URDF; see [From a URDF](#from-a-urdf).

- **Joints.** With a `kinematics_url`, the first N actuated hinge or slide joints in the MJCF's body
  tree, where N is the kinematics file's joint count. They must form one chain
  from the base; otherwise configuring fails and lists what it found. Set
  `joints` to choose them yourself.
- **Actuators.** The actuator whose transmission targets each joint, whatever
  its name. Each must be a position actuator (`<position>` or
  `<general biastype="affine">`) with gear 1 and gain equal to `kp`, because
  the arm writes joint positions to `ctrl`.
- **Home.** `home_joints` when set; otherwise the `home_keyframe` keyframe's
  `ctrl` for those actuators, or its joint `qpos` when the keyframe sets no `ctrl`.
- **Gripper.** An actuator in the arm MJCF that drives none of the arm joints
  is its integrated gripper (see the gripper model).
- **Options.** The arm file's own non-default `<option>` `cone` and
  `impratio` go into the scene, as a gripper's or robot's do. This applies
  with or without a `kinematics_url`.

## Derived kinematics

- **The chain.** The hinge and slide joints on `flange_site`'s body and its
  ancestors, base first. A configured `joints` list must be exactly that
  chain. A body with two joints, a ball or free joint, or a hinge whose `pos`
  isn't zero is an error (a slide's `pos` is fine). Static bodies between
  joints are folded into the shape of the jointed body above them. Set
  `kinematics_url` for an arm like that.
- **Limits.** Taken from each joint's `range`. A hinge without one gets
  ±360° with a warning. A slide without one is an error.
- **Shapes.** Each link's collision geoms are fitted to one box or capsule
  for the planner. MuJoCo keeps colliding with the MJCF's own geoms
  (`collision` defaults to `"mesh"`), because the fitted shapes are
  conservative and can jam an arm in contact. `"kinematics"` makes MuJoCo use
  them too.
- **Meshes.** `planning_geometry` `"mesh"` serves each link's collision
  geoms instead of the fitted shape: a mesh geom as its convex hull (what
  MuJoCo collides), a primitive as triangles, merged into one PLY per link.
  The planner's shapes then match the sim's, at some cost in planning time
  (the Panda's mug pick planned no slower).
- **3D models.** `visual_models` `true` serves each link's visible geoms
  (groups 0–2, not transparent) through `Get3DModels` as a GLB, in their
  colours. The 3D viewer draws them on the link's collider; set its arm
  render setting to "model" to see them in place of the colliders. A link with
  no collision geoms has no collider, so its model isn't drawn. A Menagerie
  arm's models are about 5 MB in all.
- **The frame check.** It still runs, and with derived kinematics it fails
  only on a module bug.

Configuring also checks that the two files describe the same arm: the MJCF's
`flange_site`, with the offsets, must land within 5 mm and 2° of the
kinematics file's end effector at all-zero joints, at home, and at a mixed
pose. If not, the error names the joint position and the disagreement, and
when one fixed transform at the flange (or the base) explains it, it prints
the `flange_offset` (or `base_offset`) to set:

```
arm pick-arm: the MJCF flange and the kinematics file's end effector disagree by 0.7 mm and 180.0 deg at the mixed joint position [...] ...; try flange_offset: {"translation": {"x": 0.0, "y": 0.0, "z": -0.6}, "orientation": {"o_x": 0.0, "o_y": 0.0, "o_z": 1.0, "theta": -180.0}}
```

Vendor and Menagerie link lengths differ by about a millimetre, which passes.
Paths can point anywhere on the machine, including a registry package's
directory; a relative path is under this module's `assets/`.

## From a URDF

Point `mjcf` at the arm's `.urdf` (see [Bring your own robot](../bring-your-own-robot.md)
to get one from a xacro) and leave out `kinematics_url`:

- **Kinematics.** `GetKinematics` serves the URDF pruned to the links and
  joints from its root to `flange_link`, with its collision meshes (STL or
  PLY), so Viam's planner and the sim read the same file. A file with one end
  link (a link no joint hangs off) needs no `flange_link`; with several,
  configuring fails and lists them. An explicit `kinematics_url` still wins:
  an SVA file needs `joints` set, and a URDF one can't have mesh collisions
  (the planner gets no mesh bytes with it).
- **Geometries.** The collision geometry rides in `GetKinematics`, and
  `GetGeometries` answers "unimplemented" so viam-server poses it at the
  current joints itself (labelled `<arm>:<link>`; RDK 1.15 or later). It's
  what the planner reads too.
- **3D models.** `visual_models` `true` serves each link's `<visual>`s
  (STL, PLY or OBJ meshes, boxes, cylinders, spheres, in their `<material>`
  colours, textures dropped) through `Get3DModels` as a GLB keyed by link
  name, in the frame of the link's first `<collision>` (RDK merges a cylinder
  and two spheres into one capsule, so such a link's model may sit offset). A
  link with no collision has no collider to draw on, so gets no model. A
  visual mesh that can't be read (a DAE) is skipped with a warning. Not with
  a `kinematics_url`.
- **Joints and servos.** The arm's joints are the kinematics' joints. Each
  gets a position servo that reaches the joint's `<limit effort>` at about 2°
  of error, damped by the joint's inertia; a joint without an effort limit is
  an error. Every link is gravity-compensated.
- **Flange.** The module adds `attachment_site` at `flange_link`; a gripper
  attaches there.
- **Collision.** The URDF's own collision geoms. Links already touching at
  home are excluded from colliding with each other (a vendor's base and
  shoulder hulls often overlap a little, which would jam the first joint).
- **Planning speed.** The planner checks the URDF's full collision meshes,
  which can make planning slow with dense meshes. An SVA `kinematics_url`
  with simple shapes (and `joints`) plans faster.

## Collision shapes

With an SVA kinematics file that gives its links geometry (both bundled arms'
do), MuJoCo collides the arm with the same boxes, spheres and capsules Viam's
planner uses: each one is added to the MuJoCo body that carries it, named
`<arm>/viam_<link>`, and all of that body's own collision geoms are turned off.
The MJCF's link bodies must be named. Links with only a placeholder (smaller
than 5 mm, like the Lite6 base's 1 mm sphere) keep their MJCF collision geoms,
and a gripper in its own bodies is never changed. A gripper whose geoms sit
directly on the last link's body loses them too, so use `collision` `"mesh"`
for such an arm. Pairs of
links already touching at home are excluded from collision, as the planner
ignores collisions present at its start.

Where a planner shape is slimmer than the link, the visual mesh can sink a few
millimetres into an obstacle; where it is fatter, the arm stops short. Set
`collision` to `"mesh"` to collide the MJCF's own geoms instead.
