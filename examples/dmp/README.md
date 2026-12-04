# Dynamic motion primitives

One recorded demonstration of a UR5e opening one drawer opens all 9 drawers in 3 cabinets placed around
the arm. The cabinets stand 750 mm from the base, one straight ahead and two turned 40 degrees either way,
so their drawers open along three different axes.

- [`drawers.json`](drawers.json): the cell. A UR5e with a Robotiq 2F-85, and three
  [scene](../../docs/models/scene.md) components that place [`cabinet.xml`](cabinet.xml), a three-drawer
  cabinet, by their frames.
- [`record_demo.py`](record_demo.py): records the demonstration on the sim, opening the center cabinet's
  middle drawer. The result, [`demo_drawer.json`](demo_drawer.json), is committed, so you can skip this.
- [`dmp_sweep.py`](dmp_sweep.py): plans, checks, plays and scores all 9 handles from that recording.

Copy `drawers.json` to the machine and replace both `/ABSOLUTE/PATH/TO/viam-mujoco-sim` placeholders: the
module's `run.sh` (`make run.sh` generates it) and the `cabinet.xml` path. Then:

```sh
uv run examples/dmp/record_demo.py <machine address> <api key id> <api key>   # optional
uv run examples/dmp/dmp_sweep.py run <machine address> <api key id> <api key> [--images DIR]
```

The scripts declare their own dependencies
([movement_primitives](https://github.com/dfki-ric/movement_primitives), pytransform3d, the Viam SDK), so run
them with `uv run <script>`, not `uv run python <script>`. `--images DIR` saves one `scene-cam` frame per
handle after its pull.

`plan` and `score` split the run in two, for driving the arm from another client. `--demo` goes before the
subcommand:

```sh
uv run examples/dmp/dmp_sweep.py [--demo demo.json] plan --out dmp_plans.json
# play each case's start_joints_deg and waypoints_deg, save opened_mm and holding per case
uv run examples/dmp/dmp_sweep.py score --plans dmp_plans.json --measured measured.json
```

The tests need no machine:

```sh
uv run --with movement-primitives --with pytransform3d pytest tests/test_dmp_example.py
uv run pytest tests/test_dmp_cabinet.py
```

## How it works

- **The recording.** [`record_demo.py`](record_demo.py) plays a scripted open of the center cabinet's drawer 1
  and samples `GetEndPosition` at about 50 Hz. It marks four phases: *reach* (to a pre-grasp pose 100 mm in
  front of the handle), *move in* (to the grasp), *pull* (200 mm straight out) and *retreat* (50 mm further
  out), with the times it reached the pre-grasp, closed on the handle and let go. The committed recording has
  409 samples over 8.5 s, and the drawer opened 196.8 mm while it was recorded.
- **The reach is the only DMP.** A [dynamic motion primitive](https://doi.org/10.1162/NECO_a_00393) is a
  spring toward a goal plus a learned shape term, so it fits a move whose goal changes. Only the reach has
  one: it ends at the pre-grasp pose of whichever handle is the target. [`dmp_skill.py`](dmp_skill.py) fits
  movement_primitives' `CartesianDMP` (25 weights per dimension, position and orientation together) to the
  reach and rolls it out from the ready pose to the target's pre-grasp pose.
- **The rest is carried.** Move in, pull and retreat are the demo's own segments, moved rigidly from the
  demo handle's grasp frame onto the target's. A DMP fitted in the handle frame and rolled out to the same
  relative goal reproduces the demo, so fitting one adds nothing. Carrying also keeps the pull on each
  cabinet's slide axis. A world-frame DMP over the whole move would bend the pull off the axis of a turned
  cabinet.
- **Grasp poses.** The cabinet frames come from `drawers.json`. A grasp is the cabinet's frame plus the
  handle offsets from `cabinet.xml`: the bars are 35 mm in front of the drawer fronts at 210, 390 and 570 mm
  high. The gripper is level, pointing into the cabinet, its fingers opening up and down across the bar, the
  fingertips 15 mm past the bar's centre.
- **IK.** [`kinematics.py`](kinematics.py) solves each 10 ms point with damped least squares against the
  arm's own SVA kinematics file, seeded with the previous point so the arm keeps one configuration.
- **Checks before moving.** Joint limits; IK convergence; a configuration flip (any joint stepping more than
  5 degrees between 10 ms points); clearance from the floor and from each cabinet, using the kinematics file's
  link capsules plus a capsule for the gripper against each cabinet's panels as oriented boxes. During move in
  and pull, the target cabinet's front box is skipped: the gripper touches it there by design. Its other
  panels and every other cabinet still count.
- **Playback.** Every 10th point (0.1 s apart) goes to `MoveThroughJointPositions`. `Grab` and `Open` return
  at once, so the script polls `IsHoldingSomething` until the jaw has closed on the handle, and after the
  pull, polls the jaw position in its `meta` until it is open again. Then it reads the cabinet's drawer
  sensor.

## Scoring

| Criterion | Threshold |
|---|---|
| Safe | the pre-move checks pass: IK converges, no joint-limit hit, no configuration flip, positive clearance |
| Opened | the drawer sensor reads at least 150 mm |
| Held | the reading is within 25 mm of the commanded 200 mm pull, so the gripper kept hold of the handle |

The reach shape error is reported but not scored. It is the RMS distance between the reach rollout and the
demo's reach after the best rotation, uniform scale and translation of one onto the other: how much the path's
shape changed, not where it went.

## Results on the sim

One run of all 9 handles:

| Handle | Opened (mm) | Held | Closest pre-move clearance (mm) | Max joint step (deg) | Reach shape error (mm) |
|---|---|---|---|---|---|
| cabinet-left/drawer_0 | 196.5 | yes | 25.5 (front) | 1.3 | 28.4 |
| cabinet-left/drawer_1 | 196.1 | yes | 25.5 (front) | 0.96 | 34.0 |
| cabinet-left/drawer_2 | 195.7 | yes | 25.5 (front) | 0.67 | 51.6 |
| cabinet-center/drawer_0 | 196.5 | yes | 40.2 (plinth) | 0.79 | 26.9 |
| cabinet-center/drawer_1 | 196.3 | yes | 47.5 (front) | 0.57 | 0.5 |
| cabinet-center/drawer_2 | 195.5 | yes | 47.5 (front) | 0.53 | 35.9 |
| cabinet-right/drawer_0 | 196.4 | yes | 40.2 (plinth) | 0.91 | 34.0 |
| cabinet-right/drawer_1 | 196.3 | yes | 50.2 (front) | 0.74 | 32.9 |
| cabinet-right/drawer_2 | 195.5 | yes | 50.2 (front) | 0.73 | 37.2 |

- All 9 handles were safe, opened and held. Each drawer opened between 195.5 and 196.5 mm against the 200 mm
  commanded pull.
- The closest pre-move clearance was 25.5 mm, to the left cabinet's drawer fronts. The largest joint step was
  1.3 degrees between 10 ms points, well under the 5 degree flip limit.
- Reach shape error runs from 0.5 mm (the demo handle itself, which the DMP reproduces) to 51.6 mm (the left
  cabinet's top drawer). It is descriptive: nothing here sets a limit for it.
- Collision results come from the capsule and box check; the sim was not queried for contacts.

## Things to know

- **Reaches start from a ready pose, not from home.** Every run first moves to (-180, -90, 90, -90, -90, 0)
  degrees, the home pose with the base turned to face the cabinets. From the reset home, the world-frame reach
  to the right cabinet would pass over the base axis and IK fails.
- **The retreat is 50 mm, not 100.** The first sweep, with a 100 mm retreat, opened all 9 drawers. But on all
  three drawer-0 handles the arm stalled on the retreat's last waypoint: wrist 1 stopped about 31 degrees
  short, with the arm folded into the floor. The capsule check has no floor contact for the folded wrist and
  no self-collision check, so it passed the plan. 50 mm is enough for the fingertips to clear the bar.
- **Each capsule sits in its own link's start frame.** The PR's original [`kinematics.py`](kinematics.py)
  placed each link's capsule one link too far along the arm. It now uses each link's start frame, as RDK does.
- **Placement.** The cabinet fronts are 750 mm from the base at -40, 0 and +40 degrees. The handles are at
  210, 390 and 570 mm; lower than 210 and the wrist reaches the floor.
- **Drawers are siblings in the MJCF.** Their contacts are not filtered, so the drawer fronts have 10 mm gaps
  and clearance, not a contact filter, keeps them off the carcass and off each other.
- **The motion planner sees the drawers closed.** The scene's geometry is what Viam's planner sees
  (see [scene](../../docs/models/scene.md)), and the drawers are in it at their closed positions, so the
  builtin motion service doesn't know a drawer is open. This example plans its own joint paths.
- **The sim's flange is about 0.7 mm off the SVA kinematics file.** `GetEndPosition` comes from the MuJoCo
  model, IK and the checks use the SVA file.
- **Collision checks are capsules against boxes, not sim contacts.** They are approximate: a plan
  that passes can still touch in the sim, and one that fails might not. The floor-folded retreat above is one
  case the check missed.
