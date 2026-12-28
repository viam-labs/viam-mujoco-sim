# Pick

Single-arm pick cells, with no task script; drive them from any Viam client or the agent skill's `cell.py pick` (see [Build a cell with an agent](../../README.md#build-a-cell-with-an-agent)).

- [`lite6-pick.json`](lite6-pick.json): a UFactory Lite6 and its gripper, a block and a bin. This is the smallest complete cell.
- [`ur5e-pick.json`](ur5e-pick.json): the same cell with a UR5e and a Robotiq 2F-85.
- [`scene-pick.json`](scene-pick.json): a Lite6 at the bundled MJCF workbench, picking its blocks into the bin (see [scene](../../docs/models/scene.md)).

In the first two, `pick_block` starts parked out of reach at x = 2.5 m on purpose. Move it into reach with the
world's `set_prop_pose` DoCommand (see [world](../../docs/models/world.md#docommand)). With an arm and gripper
configured, the builtin motion service plans for the arm as it would for a real one.
