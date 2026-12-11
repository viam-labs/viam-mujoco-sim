# Dynamic motion primitives

This folder holds two DMP examples on a UR5e: [opening drawers](#opening-drawers), where one recorded demo
opens 9 drawers, and [wiping](#wiping), where one recorded zigzag wipes patches of 8 sizes against the
motion planner.

## Opening drawers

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

### How it works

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

### Scoring

| Criterion | Threshold |
|---|---|
| Safe | the pre-move checks pass: IK converges, no joint-limit hit, no configuration flip, positive clearance |
| Opened | the drawer sensor reads at least 150 mm |
| Held | the reading is within 25 mm of the commanded 200 mm pull, so the gripper kept hold of the handle |

The reach shape error is reported but not scored. It is the RMS distance between the reach rollout and the
demo's reach after the best rotation, uniform scale and translation of one onto the other: how much the path's
shape changed, not where it went.

### Results on the sim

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

### Things to know

- **Reaches start from a ready pose, not from home.** Every run first moves to (-180, -90, 90, -90, -90, 0)
  degrees, the home pose with the base turned to face the cabinets. From the reset home, the world-frame reach
  to the right cabinet would pass over the base axis and IK fails.
- **The retreat is 50 mm.** At 100 mm the arm stalls after pulling a bottom drawer: it is folded tight
  against itself and the floor, which the capsule check (no self-collision, coarse capsules at the wrist)
  doesn't see. 50 mm is enough for the fingertips to clear the bar.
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
- **MoveThroughJointPositions takes one waypoint per 20 ms sim tick.** The drawer's 0.1 s waypoint spacing
  therefore plays faster than it was recorded, up to the 60 deg/s joint cap. All 9 drawers opened anyway.

## Wiping

One recorded zigzag wipe of a 200 x 200 mm patch wipes patches from 120 x 120 to 400 x 360 mm, with a
spring-loaded wiper pressed on a table. The DMP is compared with the builtin motion service planning the same
corners.

- [`wipe.json`](wipe.json): the cell. A UR5e carrying the wiper and a table.
- [`wiper.xml`](wiper.xml): the wiper. A 100 x 60 mm pad of 5 x 3 boxes on a 20 mm slide, driven by a soft
  position servo (kp 2000 N/m) that acts as the spring, on a sprung gimbal pivoting at the pad face.
- [`wipe_table.xml`](wipe_table.xml), made by [`make_wipe_table.py`](make_wipe_table.py): a table whose
  surface holds a 20 x 18 grid of 20 mm touch cells (400 x 360 mm), served by one sensor component,
  `table-grid`.
- [`record_wipe.py`](record_wipe.py): records the demonstration. It plays a scripted 4-lane zigzag over
  200 x 200 mm at 100 mm/s (0.5 s ramps, corners rounded over 0.1 s), pressed, and samples `GetEndPosition` at
  about 50 Hz. The result, [`demo_wipe.json`](demo_wipe.json), is committed (841 samples, 17.5 s, pad
  compression 5.0 to 9.6 mm), so you can skip this.
- [`wipe_skill.py`](wipe_skill.py): the DMP, the constants and the scoring.
- [`wipe_sweep.py`](wipe_sweep.py): runs every method on every patch and scores them.

Copy `wipe.json` to the machine and replace the `/ABSOLUTE/PATH/TO/viam-mujoco-sim` placeholders: the
module's `run.sh`, `wiper.xml` and `wipe_table.xml`. Then:

```sh
uv run examples/dmp/record_wipe.py <machine address> <api key id> <api key>   # optional
uv run examples/dmp/wipe_sweep.py run <machine address> <api key id> <api key> \
  [--methods dmp,naive,constrained] [--patches 200x200,...] [--images DIR]
```

The tests need no machine:

```sh
uv run --with movement-primitives --with pytransform3d pytest tests/test_dmp_wipe.py
uv run pytest tests/test_dmp_wipe_mjcf.py
```

### How it works

- **The DMP is fitted in the patch frame.** x runs along the lanes, y between them. It is a
  [dynamic motion primitive](https://doi.org/10.1162/NECO_a_00393) fitted to the demo's zigzag.
- **Scaling.** movement_primitives' DMP (Pastor 2009) does not scale its shape by goal minus start, and a
  4-lane zigzag ends on the side it started, so goal minus start is 0 across the lanes. `rollout()` therefore
  scales the forcing weights, the start and the goal per axis by patch size over demo size, and the duration by
  path length. That is the same as resizing the demo, and exact at equal duration. What the DMP adds is one
  smooth timed path, played in one `MoveThroughJointPositions` call. Offline, the corner misses are at most
  10 mm across the 8 patches.
- **Three methods share the approach, the press and the corners.** The DMP plays its path in one call. The
  baselines use the motion service's `Move` to each of the 8 zigzag corners (7 legs): *naive*, with no
  constraint, and *constrained*, with a `LinearConstraint` of 2 mm and 1 degree.
- **The planners need a collision allowance.** Both need a `CollisionSpecification` allowing the wiper's
  extended pad copies (`wiper:pad_N:closed`, `wiper:pad_plate:closed`) against `table:top`. Without it every
  pressed goal fails with "violation between table:top and wiper:pad_plate:closed".

### Scoring

| Metric | Meaning |
|---|---|
| Coverage % | patch cells that read more than 0.3 N at any 20 Hz poll |
| Overspill | cells touched outside the patch |
| Stops | times the flange speed fell below 5 mm/s mid-wipe |
| Contact held | the pad's compression stayed between 3 and 17 mm |
| Exec s | time spent wiping |
| Plan s | time to plan |

For the planners, `plan_s` is whole `Move` calls, planning and execution, so it is not comparable with the
DMP's offline `plan_s`.

### Results on the sim

One run of 8 patches with all 3 methods. All 24 cases were safe and none failed.

| Patch | Method | Coverage % | Overspill | Stops | Contact held | Exec s | Plan s |
|---|---|---|---|---|---|---|---|
| 120x120 | dmp | 100 | 35 | 0 | yes | 6.95 | 0.39 |
| | naive | 100 | 36 | 3 | no | 7.46 | 7.46 |
| | constrained | 100 | 36 | 6 | no | 10.65 | 10.66 |
| 200x200 | dmp | 100 | 55 | 0 | yes | 11.14 | 0.60 |
| | naive | 74 | 49 | 3 | no | 8.79 | 8.79 |
| | constrained | 100 | 56 | 6 | no | 14.50 | 14.52 |
| 300x200 | dmp | 100 | 70 | 0 | yes | 15.40 | 0.79 |
| | naive | 41.3 | 41 | 4 | no | 9.71 | 9.71 |
| | constrained | 100 | 71 | 6 | no | 18.24 | 18.24 |
| 400x200 | dmp | 100 | 60 | 0 | no (min 2.97 mm) | 19.66 | 0.98 |
| | naive | 27.5 | 15 | 4 | no | 10.68 | 10.68 |
| | constrained | 100 | 60 | 6 | no | 21.88 | 21.88 |
| 200x300 | dmp | 100 | 62 | 0 | yes | 12.11 | 0.65 |
| | naive | 66 | 53 | 3 | no | 9.12 | 9.13 |
| | constrained | 100 | 65 | 6 | no | 15.37 | 15.36 |
| 300x300 | dmp | 100 | 76 | 0 | yes | 16.37 | 0.84 |
| | naive | 36 | 53 | 3 | no | 10.05 | 10.04 |
| | constrained | 100 | 81 | 6 | no | 19.04 | 19.04 |
| 400x360 | dmp | 99.7 | 0 | 0 | yes | 21.17 | 1.08 |
| | naive | 25.6 | 0 | 4 | no | 11.17 | 11.17 |
| | constrained | 99.7 | 0 | 6 | no | 23.37 | 23.36 |
| 200x360 | dmp | 100 | 33 | 0 | yes | 12.72 | 0.68 |
| | naive | 61.7 | 35 | 3 | no | 9.23 | 9.23 |
| | constrained | 100 | 36 | 6 | no | 15.86 | 15.85 |

- **DMP.** It covered 99.7 to 100% with no stops and held contact on 7 of 8 patches. On 400x200 the
  compression dipped to 2.97 mm at the far reach.
- **Naive planner.** Its free paths lift the pad off the table between corners: compression fell to -0.5 mm,
  the pad fully extended in the air. Coverage falls to 26% on the largest patch.
- **Constrained planner.** It covered 99.7 to 100% but stopped 6 times, once per inner corner, and took
  1.1 to 1.5 times the DMP's time. Contact dropped near 0 on the legs toward -x. In a traced re-run of the
  200x200 constrained case, the flange rose 12 to 13.5 mm above its command there, against about 7 mm
  elsewhere. Likely because each leg is planned from the arm's measured pose, which the pad's push has
  already lifted. The DMP plays one commanded path.
- **Overspill is built in.** The pad (100 mm across the lanes) is centred on the lane ends, so it hangs up to
  50 mm past every patch smaller than the grid, for every method. 400x360 shows 0 because the patch is the
  whole grid.
- **The grid is too coarse for the fixed-lane limit.** The 360 mm tall patches were meant to show it: lanes
  120 mm apart and a 100 mm pad leave 20 mm gaps. But the 20 mm touch cells count any contact, so a 20 mm gap
  rarely leaves a whole cell untouched.

### Things to know

- **The sim UR5e gives 4 to 8 mm under the pad's 30 to 40 N push.** The press is 15 mm commanded for 5 to
  9.6 mm actual.
- **The demo's recorded z is replaced by the commanded height when fitting.** Otherwise the DMP learns the lift
  and the replay lifts again.
- **`path_tolerance_delta_deg` is 1.5 in `wipe.json`.** Pressed joints cannot land within the default 0.5
  degrees, and each move waited about 11 s.
- **The wiper needs the gimbal.** The arm holds the flange about 0.6 degrees off level under load, and a rigid
  pad unloaded one side.
- **Playback sends every 2nd 10 ms point** (`PLAYBACK_STRIDE`), so the wipe plays at its recorded speed.

## Through the motion-skills service

[`dmp_sweep.py`](dmp_sweep.py) and [`wipe_sweep.py`](wipe_sweep.py) can run the DMP through a
`viam-labs:motion-skills:dmp` generic service on the machine instead of locally. The service plans, checks
and plays the skill itself, using the gripper's geometries as the tool shape. The sweep sends one `run`
DoCommand per case and scores the result as before.

```sh
uv run examples/dmp/dmp_sweep.py run <machine address> <api key id> <api key> --service skills
uv run examples/dmp/dmp_sweep.py run <machine address> <api key id> <api key> --service skills --visual
uv run examples/dmp/wipe_sweep.py run <machine address> <api key id> <api key> --service skills
```

`--skill NAME` on either sweep runs a fitted skill instead of `drawer_open` / `wipe_patch`.

- `--service NAME`: the service's name on the machine. `dmp_sweep.py` runs the `drawer_open` skill and
  `wipe_sweep.py` the `wipe_patch` skill. With it, `wipe_sweep.py` runs only the `dmp` method, through the
  service; the planner baselines are skipped.
- `--visual` (`dmp_sweep.py`, needs `--service`): each handle is found with the service's `find` from the
  reset pose, then run as a pose goal at the found point, with the offset `{x: -5, z: -3}` for the bar's
  visible front and top.

The machine needs the motion-skills module and the service. The visual sweep also needs the vision services
(a color detector and a `viam:vision:detections-to-segments` segmenter per camera). Start from the motion-skills
repo's `examples/`: `sim-drawers.json` for the drawers, with the vision services, and `sim-wipe.json` for the
wipe. They add to the cell configs here, [`drawers.json`](drawers.json) and [`wipe.json`](wipe.json).

### Recording into a sequence

`record_demo.py` and `record_wipe.py` take `--capture CTL --recorder NAME` (both or neither): the
capture-control sensor and the recorder sensor. Capture starts after the world reset and the move to
ready, and a 0.5 s pause lets it run before the arm moves. The scripts' JSON output is unchanged, and
each prints `capture window: <start> .. <end>`. The drawer sends a `mark` after reach, after move_in and
after pull, just before the jaw opens (4 phases: reach, move_in, pull, retreat). The wipe sends one after
approach and one after press (3 phases), and stops capture before the wiper opens.

For training on several recordings (M3) the recorder also needs each one's goal and params, so after its
`reset` the scripts send them: `record_demo.py` the drawer's goal in its cabinet's frame (what `dmp_sweep.py`
sends; pick the drawer with `--cabinet NAME --drawer N`, and start from a moved pose with
`--start-offset DX,DY,DZ` in mm), `record_wipe.py` the table origin and `{"w_mm", "h_mm"}` (`--size WxH`).
Runs that are not the default demo write no demo file unless `--out` is given.
`record_set.py` records a set and prints each capture window; find the sequence ids from them with
`list_sequences`:

```
uv run examples/dmp/record_set.py drawer|wipe <address> <key id> <key> --capture capture --recorder recorder [--n N]
```

`drawer` cycles the three cabinets and drawers (6 by default, no repeats up to 9) with start offsets of
up to 30 mm per axis; `wipe` records 5 patch sizes from 120x120 to 400x200. Once the data has synced, fit the skill:

```json
{"fit": {"sequence": "<id>", "skill": "drawer_rec", "like": "drawer_open",
         "goal": {"pose": {"x": 35, "y": 0, "z": 390, "o_z": 1}, "frame": "cabinet-center"}}}
```

### Results on the sim

| Sweep | Result |
|---|---|
| drawer_open, pose goals, 3 cabinets × 3 drawers | 9/9 opened 200 mm and held, min clearance 10 mm with the gripper's geometries (14 capsules) |
| drawer_open, visual goals (find from the reset pose, offset {x:-5, z:-3}) | 9/9 opened and held; find error 0.9–7.8 mm, mostly along the bar |
| wipe_patch, 6 patches 120×120 to 400×200 / 300×300 | 6/6 at 100 % coverage, contact held, 0 stops |
| drawer_rec (fitted from one recording), pose goals | 9/9 opened and held |
| drawer_rec, visual goals | 9/9 opened and held |
| wipe_rec (fitted from one recording), the same 6 patches | 6/6 safe, 100 % coverage, 0 stops, contact held 5/6; 400×200 is on the contact limit for M1's skill too |
| drawer_open_trained (6 demonstrations, trained in a Viam job), pose goals | 9/9 opened and held |
| drawer_open_trained, visual goals | 9/9 opened and held |
| wipe_patch_trained (5 demonstrations, 120×120 to 400×200), the same 6 patches | 6/6 safe, 100 % coverage, 0 stops, contact held 6/6; spread 10.1 mm between demonstrations, from the 120×120 demo's fixed corner rounding |

Plans take about 2.5 s on the sim.
