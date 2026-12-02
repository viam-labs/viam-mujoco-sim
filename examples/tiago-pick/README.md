# Semi-humanoid: TIAGo++

`tiago` is TIAGo++'s upper body as a robot file riding the `pal_tiago_base`
base, made from the
[MuJoCo Menagerie's `pal_tiago_dual`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/pal_tiago_dual)
(Apache-2.0, PAL Robotics; see [`assets/pal_tiago_dual/README.md`](../../assets/pal_tiago_dual/README.md)).
Its limbs are four arms: the torso lift (`tiago_torso`, one slide joint,
0–350 mm) framed on the robot, and the two 7-joint arms (`tiago_arm_left`,
`tiago_arm_right`) and the 2-joint head (`tiago_head`, pan and tilt, its end
effector the head camera: +Z along the view) framed on the torso. Every frame
offset is zero:

```json
{ "name": "tiago-base", "api": "rdk:component:base", "model": "viam-labs:mujoco-sim:base",
  "frame": { "parent": "world" }, "attributes": { "world": "sim-world", "asset": "pal_tiago_base" } },
{ "name": "tiago", "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:robot",
  "frame": { "parent": "tiago-base" }, "attributes": { "world": "sim-world", "asset": "tiago" } },
{ "name": "torso", "api": "rdk:component:arm", "model": "viam-labs:mujoco-sim:arm",
  "frame": { "parent": "tiago" }, "attributes": { "world": "sim-world", "robot": "tiago", "asset": "tiago_torso" } },
{ "name": "left-arm", "api": "rdk:component:arm", "model": "viam-labs:mujoco-sim:arm",
  "frame": { "parent": "torso" }, "attributes": { "world": "sim-world", "robot": "tiago", "asset": "tiago_arm_left" } },
{ "name": "head", "api": "rdk:component:arm", "model": "viam-labs:mujoco-sim:arm",
  "frame": { "parent": "torso" }, "attributes": { "world": "sim-world", "robot": "tiago", "asset": "tiago_head" } },
{ "name": "head-cam", "api": "rdk:component:camera", "model": "viam-labs:mujoco-sim:camera",
  "frame": { "parent": "head" }, "attributes": { "world": "sim-world" } },
{ "name": "left-gripper", "api": "rdk:component:gripper", "model": "viam-labs:mujoco-sim:gripper",
  "frame": { "parent": "left-arm" }, "attributes": { "world": "sim-world", "mount": "left-arm", "asset": "tiago" } }
```

It starts at its `home` keyframe: torso at 175 mm, upper arms down with the
forearms and grippers forward (each arm `[-6.9, 81.4, 81.4, 126.6, -6.3,
-54.4, 106.6]` degrees), head level. The arms are mirror images, so the same
joint values are mirror poses. The kinematics files' shapes don't touch
across limbs at home (RDK would ignore such a pair for the whole plan): the
torso's column starts above the base's box and its shell is narrowed to clear
the arms' shoulders. The base's box reaches up to TIAGo's antennas, so the
torso can't plan below about 60 mm.

[`examples/tiago-pick/tiago-pick.json`](tiago-pick.json) puts it 2 m from a
450 mm table with a block on it, with an 800 mm shelf to the left, odometry,
`world_state` and the builtin motion service.
[`examples/tiago-pick/tiago_pick.py`](tiago_pick.py) drives to the table, tilts
the head down and saves a head-camera image, picks the block with the left
gripper, drives to the shelf and puts it there, planning in the `tiago-base`
frame as `mobile_pick.py` does. The torso is in the left gripper's frame
chain, so the motion service moves it with the arm: down to reach the table,
up to reach the shelf (the script prints the torso before and after each
move).
