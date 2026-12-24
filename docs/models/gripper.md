# Model viam-labs:mujoco-sim:gripper

A gripper on a mujoco-sim arm or [gantry](gantry.md), driven by one actuator: the arm MJCF's own
(the Lite6's), a bundled gripper, or your own gripper MJCF, which is attached
at the arm's `flange_site` (a gantry's column foot). It is binary: `Grab` and `Open` latch the command
and return before the jaws move, like the real
Lite6 gripper. A suction gripper (an `<adhesion>` actuator) has no jaws: `Grab` turns the
vacuum on and `Open` turns it off. Adhesion pulls only through the cup's
contacts, so a violent move can tear the object off.

| `asset` | Gripper | On | Frame `translation.z` (TCP) | Its shape for the planner |
|---|---|---|---|---|
| `lite6_gripper` (default) | The Lite6's own, in its MJCF | `lite6` | 81.1 mm | its file's gripper bodies, open and closed |
| `robotiq_2f85` | Robotiq 2F-85 | `ur5e` or your own arm | 155.8 mm | served (fingers open along x, ~100 mm across the pads open) |
| `robotiq_epick` | Robotiq ePick (suction, one 45 mm cup) | `ur5e` or your own arm | 130 mm | served |
| `aloha` | ALOHA's own, in its robot file (open and closed swapped to match its actuator) | `aloha_left`, `aloha_right` | 0 mm (the arm's end effector is the gripper) | none: the arm's kinematics carry it |
| `tiago` | TIAGo++'s own, two coupled fingers on one actuator, in its robot file (open 45 mm a finger; open and closed swapped) | `tiago_arm_left`, `tiago_arm_right` | 0 mm (the arm's end effector is between the fingertips) | none: the arm's kinematics carry it |

A gripper from its own file (a bundled one, or your `mjcf`) serves its shape
to the motion planner from `GetGeometries`: each of its colliding geoms,
meshes as convex hulls of at most 32 vertices and boxes, spheres and capsules
as themselves, in its Viam frame. A part that moves with the jaw is served
twice, open and closed (labelled `:open` and `:closed`), so a plan clears the
fingers either way; the 2F-85 serves 26 shapes. RDK asks for them because
the gripper serves no kinematics, and checks them as well as any frame
`geometry`, so an existing frame box now adds to the served shape: remove
it. Its `frame.parent` must be its `mount` (or `arm`). A gripper in its arm's
or robot's own file (`lite6_gripper`, `aloha`, `tiago`, a robot's hand) serves
its own bodies the same way, measured from the arm's flange site with the file
settled at its home: the frame box the Lite6's gripper needed before is no
longer needed, and adds to the served shape.

Every jaw gripper, and the ePick, switches the whole scene to elliptic friction
cones with `impratio` 10 while configured. The 2F-85 and the ePick take them
from their own MJCF options, and every other jaw gripper gets them by default.
A robot or gripper file that sets either option keeps its own value.
Grasping relies on these settings. With MuJoCo's default pyramidal cones, a held
object creeps down the jaws on every arm start and stop until it falls out.
They also add drag to parcels sliding on a belt, so a cell with no jaw gripper
keeps the defaults. The ePick's cup pulls with up to 100 N; it carries a 1 kg carton
through moves streamed at `max_joint_deg_s` 30, as MoveThroughJointPositions
streams them.

## Configuration

```json
{
  "name": "pick-gripper",
  "api": "rdk:component:gripper",
  "model": "viam-labs:mujoco-sim:gripper",
  "frame": {
    "parent": "pick-arm",
    "translation": { "x": 0, "y": 0, "z": 81.1 }
  },
  "attributes": {
    "world": "sim-world",
    "mount": "pick-arm",
    "sensorless": true
  }
}
```

The frame's `parent` is the arm. Its `z` puts the planner's tool point at the
fingertip center: use the TCP value from the table above, or for your own

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `mount` | string | Yes | | The arm or gantry this gripper is on. `arm` is accepted as its older name; set one of the two. |
| `asset` | string | No | `"lite6_gripper"` | A bundled gripper, see above. An attached gripper on an arm whose MJCF already has one (the `lite6`) is an error. On a gantry set `asset` or `mjcf`: the default is the Lite6's own gripper. |
| `mjcf` | string | No | | Instead of `asset`: your gripper's MJCF (`.xml`) or URDF (`.urdf`), attached at the arm's flange site; a path like the arm's `mjcf`. An MJCF needs exactly one actuator, and its root bodies and jaw joint must be named; a suction gripper has an `<adhesion>` actuator on its cup body instead of a jaw. A URDF needs exactly one movable joint that isn't a `<mimic>`, with `<limit effort>` and a range: the module drives it with a position servo sized like a URDF arm's, and `<mimic>` fingers follow it. Use an MJCF for other designs. |
| `mesh_dir` | string | No | `meshes/` beside the file if it exists, else the file's folder | A `.urdf` `mjcf`'s meshes, as for the arm. |
| `actuator` | string | No | inferred | The gripper's actuator. |
| `open`, `closed` | float | No | the low and high ends of the actuator's `ctrlrange` | Position actuators: the `ctrl` targets. Force actuators (`<motor>`): their signs pick the direction. An error for suction. |
| `sensorless` | bool | No | `false` | `IsHoldingSomething` reports the latched grip instead of contacts, like the real Lite6 gripper. |
| `grip_force_n` | float | No | `5` | Force grippers: the closing and opening force, within the actuator's `ctrlrange` (the Lite6's is 10). Suction: the adhesion force, up to the actuator's gain times its `ctrlrange` maximum (the default). |

## Supported API

| Method | Notes |
|---|---|
| `Open` | Latches open and returns at once. |
| `Grab` | Latches closed and returns `true` at once. |
| `Stop` | Force grippers release the force; position grippers hold the jaw where it is; suction keeps the vacuum on. |
| `IsMoving` | True while the jaws move or a `SetPercentOpen` is in flight; always false for suction. |
| `IsHoldingSomething` | See below. |
| `GetCurrentInputs` / `GoToInputs` | One value: `0` open, `1` closed. |
| `SetPercentOpen` / `GetPercentOpen` | Position grippers: `0` closed to `1` open, the `get`/`set` opening divided by 100. `SetPercentOpen` waits until the jaw stops (at the target, or blocked); a newer `SetPercentOpen` or `Stop` ends the one in flight. Force and suction grippers: not supported. |
| `GetProperties` | `percent_open_supported` is true for a position actuator, false for force and suction. |
| `GetKinematics` | Not supported; RDK falls back to `GetGeometries`. |
| `GetGeometries` | Its colliding geoms, open and closed, in its frame (see above). A gripper in its arm's or robot's own file (`lite6_gripper`, `aloha`, `tiago`) serves its own bodies' geoms (the subtree below the arm's last link that its actuator drives), from the file settled at its home with the jaw open and closed. |
| `DoCommand` | `{"command": "measure"}` returns `tcp_mm` (one number), and `jaw_gap_mm` and `finger_reach_mm` (each `{open, closed}`); for suction, `cup_diameter_mm` and `tcp_mm`. It measures a scratch copy of the gripper, never the live sim. `tcp_mm` is the fingertips' distance from the flange when open: set it as the gripper frame's `translation.z`. |
| `DoCommand` (position) | `{"command": "position"}` returns `{"position": 0-100, 100 = open; "input": 0 or 1}`: the jaw's opening as a percentage of its travel, and the latched open/close command. Handy as a data-capture `docommand_input`. |
| `DoCommand` (get, set) | Deprecated in favour of `SetPercentOpen` / `GetPercentOpen`: each logs a warning on its first use and still works. The `devrel:so101:gripper` shorthand, which `viam-labs:vla`'s `do_command` gripper speaks. `{"get": true}` returns `{"position": 0-100}`, as above. `{"set": 0-100}` drives the jaw to that opening (100 = open, clamped) and returns `{"position": <the clamped value>}`. A position gripper goes there proportionally, linear in its actuator's ctrl, so a tendon or coupled gripper lands near the value, not on it; a force or suction gripper latches open at 50 or above and closed below. Below 50 also latches `input` to 1. `"wait"` is accepted and ignored: a write never blocks. An optional `"squeeze"` (0 to 100, percentage points) closes that much further than asked when the value is below 90; the reply is the value applied. 90 or more, an open command, is never altered: a held 50 mm cube leaves the 2F-85 at about 55 (about 80 across its diagonal) and fully open reads 99.7. Use it for a policy trained on measured openings, whose closed command is the opening the held object left, too loose to grip: `vla:controller`'s `"write_args": {"squeeze": 10}`. It does not change what `get` reads; a squeezed value below 50 latches `input` to 1. With `squeeze` 10, commands from about 56 to 66 no longer release a held block. For `vla:controller`: `{"type": "do_command", "name": "<gripper>", "open_value": 100, "closed_value": 0}`. |

`IsHoldingSomething` always fills `meta`:

| Key | Meaning |
|---|---|
| `firm_grasp` | The gripper touches one object from two opposite sides. Suction: the vacuum is on and the cup touches an object that can move (a prop, not an obstacle). |
| `input` | The latched command, `0` or `1`. |
| `vacuum` | Suction only, instead of the jaw keys: the vacuum, 0 to 1 of the actuator's maximum. |
| `jaw` | The jaw joint's position, from `open` to `closed`: meters for a slide joint (the Lite6), radians for a hinge (the 2F-85). |
| `open`, `closed` | The jaw joint's limits, in the same units. |
| `jaw_m`, `open_m`, `closed_m` | The same three in meters, for slide jaws only (the Lite6). |

Its top-level answer is the latched grip when `sensorless` is true, and
`firm_grasp` otherwise. To wait for a grasp, poll until `meta.firm_grasp` is
true.
