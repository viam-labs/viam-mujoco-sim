# Dynamic motion primitives

Turn one demonstrated move into a motion that reaches new goal poses. A
[dynamic motion primitive](https://doi.org/10.1162/NECO_a_00393) (DMP) stores
the demo as a spring that pulls toward the goal plus a learned "shape" term,
so moving the goal bends the same motion toward a new target.

[`ur5e-dmp.json`](ur5e-dmp.json) is a UR5e with a Robotiq 2F-85 over a table
and a bin. [`dmp_sweep.py`](dmp_sweep.py) fits a Cartesian DMP for the flange
to one scripted demo (a pick-style transfer that lifts over the table, with a
sideways S and a 45 degree wrist turn), replays it at the demo's goal, then
plays it to 20 sampled goals and scores each one:

```sh
uv run examples/dmp/dmp_sweep.py run <machine address> <api key id> <api key>
```

The script declares its own dependencies
([movement_primitives](https://github.com/dfki-ric/movement_primitives),
pytransform3d, the Viam SDK), so run it with `uv run <script>`, not
`uv run python <script>`.

## How it works

- **Demo.** [`dmp_skill.py`](dmp_skill.py) scripts a 4 s flange path at
  100 Hz that starts and ends at rest, like a recorded hand-guided move.
- **Fit.** movement_primitives' `CartesianDMP` with 25 weights per dimension:
  position and orientation (quaternion) together.
- **Rollout.** The DMP is configured with the demo's start and a new goal pose,
  and integrated open loop.
- **IK.** [`kinematics.py`](kinematics.py) solves each point with damped least
  squares against the arm's own SVA kinematics file, seeded with the previous
  point so the arm keeps one configuration along the path. It works in Viam's
  units (mm, orientation vectors), so its poses compare directly with
  `GetEndPosition`.
- **Checks before moving.** Joint limits; a configuration flip (any joint
  stepping more than 5 degrees between 10 ms points); clearance from the table
  and bin, using the kinematics file's link capsules plus a capsule for the
  gripper.
- **Playback.** Every 10th point (0.1 s apart) goes to
  `MoveThroughJointPositions`; `GetEndPosition` is read at the end.

`plan` and `score` split the run in two, for driving the arm from another
client:

```sh
uv run examples/dmp/dmp_sweep.py plan --out dmp_plans.json
# play each case's start_joints_deg and waypoints_deg, save GetEndPosition per case
uv run examples/dmp/dmp_sweep.py score --plans dmp_plans.json --measured measured.json
```

## Scoring

| Criterion | Threshold |
|---|---|
| Goal reached | within 5 mm and 3 degrees of the goal pose, from `GetEndPosition` |
| Safe | no collision with the table or bin, no joint-limit hit, no configuration flip |
| Shape kept | for goals within 200 mm of the demo's goal: RMS shape error under 5% of the demo's 690 mm path (34.5 mm) |

The shape error is the RMS distance between the rollout and the demo after the
best rotation, uniform scale and translation of one onto the other: how much
the path's shape changed, not where it went.

## Results on the sim

One run of the 20 sampled goals (seed 7) plus the replay, played on the sim
UR5e:

| | Result |
|---|---|
| Goals reached (5 mm / 3 degrees) | 20 of 20; position error 0.61 to 0.79 mm, rotation error under 0.01 degrees |
| Replay at the demo's goal | 0.73 mm, shape error 1.0 mm |
| Collisions, joint-limit hits | none predicted; closest approach 4.4 mm (goal_03, to the table) |
| Configuration flips | 1 (goal_15: elbow flip near full extension, a 14 degree joint step) |
| Shape kept, goals within 200 mm | 8 of 9 (goal_16: 44.9 mm against the 34.5 mm limit) |

Nearly all of the position error is the fixed ~0.7 mm offset between the sim
and the kinematics file (below). The 34.5 mm shape limit was set after looking
at the rollouts, so treat the shape row as descriptive, not a pass/fail test.
Collision results come from the planner's capsule check; the sim was not
queried for contacts.

## Things to know

- **The sim's flange is about 0.7 mm off the kinematics file.** `GetEndPosition`
  comes from the MuJoCo model, IK and the planner use the SVA file; the two
  disagree by a fixed ~0.7 mm in the shoulder frame. It counts against the
  5 mm budget.
- **A DMP's path can leave the workspace when its goal doesn't.** The forcing
  term scales with the goal-minus-start offset per axis, so a goal far out
  stretches the demo's lift and sideways S with it. One sampled goal pulls the
  path to full elbow extension, where the IK flips the elbow mid-move. The
  pre-move checks catch it; a "play primitive to pose" service should refuse
  such a plan rather than play it.
- **`smooth_scaling` trades goal accuracy for shape.** movement_primitives'
  `smooth_scaling=True` roughly halves the shape error on far goals, but its
  rollouts stop 1 to 7 mm short of the goal in the same 4 s, so the example
  keeps the classic formulation.
