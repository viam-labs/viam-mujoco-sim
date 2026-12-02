# Bring your own robot

A ROS robot's description is usually a xacro. Expand it to a URDF with the
Viam CLI (it runs xacro in Docker), then point a base's, arm's or gripper's
`mjcf` at the `.urdf`:

```sh
viam xacro convert --input-file urdf/robot.urdf.xacro --output-file robot.urdf
```

Don't add `--collapse-fixed-joints`: its output repeats each joint's
`<parent>`, `<child>` and `<origin>`, which MuJoCo refuses. A URDF's
`package://` meshes are looked up by file name in `mesh_dir` (default
`meshes/` beside the URDF if it exists, else its folder).

What to fix for realism:

- **Visuals.** MuJoCo drops a URDF's visuals (and can't load DAE meshes), so
  the robot renders its collision shapes. For the real look, convert the DAE
  visuals to OBJ or STL and add them to an MJCF.
- **Masses.** A link with geometry and no `<inertial>` gets its mass from
  geom density (water's), and configuring logs a warning naming those links.
  The expanded Husky's `base_link` comes out at 116 kg. Give those links
  `<inertial>`s.
- **Save it as MJCF to hand-tune** (friction, `priority`, masses, visuals),
  then point `mjcf` at the `.xml`:

  ```python
  import mujoco
  spec = mujoco.MjSpec.from_file("husky.urdf")
  spec.compiler.fusestatic = False  # keep base_link a body
  spec.meshdir, spec.strippath = "meshes", True
  open("husky.xml", "w").write(spec.to_xml())
  ```

## A base: the Clearpath Husky

1. Clone [husky/husky](https://github.com/husky/husky) and `cd
   husky_description`. Delete the six `accessories/` `xacro:include` lines
   near the top of `urdf/husky.urdf.xacro` (they pull packages, such as
   `lms1xx` and `realsense2_description`, that aren't in the ROS image).
2. Expand it:

   ```sh
   viam xacro convert --input-file urdf/husky.urdf.xacro --output-file husky.urdf
   ```

3. Point the base at it. Its meshes are in `meshes/` beside it, the default
   `mesh_dir`:

   ```json
   "attributes": {
     "world": "sim-world",
     "mjcf": "/path/to/husky_description/husky.urdf",
     "drive": "wheels",
     "max_linear_mps": 1.0,
     "max_angular_dps": 115
   }
   ```

## An arm: the Universal Robots UR5e

1. Clone [UniversalRobots/Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description)
   and expand the UR5e in it:

   ```sh
   viam xacro convert --input-file urdf/ur.urdf.xacro --output-file ur5e.urdf \
     --args ur_type:=ur5e --args name:=ur5e
   ```

2. Point the arm at it. The file ends in three links (`tool0`, `ft_frame` and
   `base`), so name the flange; its collision meshes are in
   `meshes/ur5e/collision`:

   ```json
   "attributes": {
     "world": "sim-world",
     "mjcf": "/path/to/Universal_Robots_ROS2_Description/ur5e.urdf",
     "mesh_dir": "meshes/ur5e/collision",
     "flange_link": "tool0"
   }
   ```

   The arm starts with all joints at zero. A bundled gripper (`robotiq_2f85`)
   attaches at `tool0` as on the bundled UR5e.

## A gripper

A URDF gripper attaches at the arm's flange like an MJCF one. It needs one
movable joint that isn't a `<mimic>` (the module drives it; `<mimic>` fingers
follow) with `<limit effort>` and a range. A gripper with several driven
joints, a tendon or suction needs an MJCF.
