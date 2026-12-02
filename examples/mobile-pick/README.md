# Mobile manipulation

[`examples/mobile-pick/husky-ur5e.json`](husky-ur5e.json) is a Clearpath Husky
(`drive: ideal`) carrying a UR5e with a Robotiq 2F-85 on its top plate, with
odometry, a block on table A 2.8 m ahead, and table B 2.8 m to the left.
[`examples/mobile-pick/mobile_pick.py`](mobile_pick.py) moves the block over one
client session:

```sh
uv run python examples/mobile-pick/mobile_pick.py <machine address> <api key id> <api key>
```

It resets the world, drives 2 m to table A, picks up the block, backs up,
turns left, drives 2 m to table B, puts the block down and reports where it
landed. Before each drive it moves the arm to a carry pose close over the
Husky, so the gripper and block stay clear of the tables. It checks every
`motion.move` result and stops with an error if a plan fails. Run it again to
start over.

RDK doesn't know the sim base has moved (see [Things to know](../../README.md#things-to-know)),
so the script plans every move in the `husky` frame. At each table it reads
the Husky's pose from odometry (`get_position` with
`extra={"return_relative_pos_m": true}`, and `get_orientation`), moves the
block's pose from `get_prop_pose` and the tables' boxes into the `husky`
frame, and passes the destination and the `WorldState` in that frame. While
it holds the block it passes it as a transform on the gripper (centred on the
tool point), so the planner keeps it clear of the tables. The tables'
obstacle components are in the frame system too, but placed relative to where
RDK keeps the Husky: more than 2 m away, out of the arm's reach. Watch it
with `scene-cam`, not the 3D scene view.
