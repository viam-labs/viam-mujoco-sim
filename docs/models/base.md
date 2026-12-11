# Model viam-labs:mujoco-sim:base

A differential-drive, skid-steer or swerve base: a bundled Viam Rover 2 or
Clearpath Husky, or your own from an MJCF or URDF file. Its chassis and driven
wheels are read from the file. It drives either ideally, exactly as commanded
with the wheels turning to match, or through its wheels on the floor. A swerve
base (each wheel on its own steering hinge) also drives sideways and
diagonally: see [Swerve](#swerve).

| Asset | What it is |
|---|---|
| `viam_rover` | A Viam Rover 2 with the dimensions from Viam's rover fragment: 381 mm wheel circumference, 356 mm track, two drive wheels and a rear caster. 0.762 m/s, 245 °/s. |
| `clearpath_husky` | A Clearpath Husky A200 from Clearpath's `husky_description` (BSD): four wheels, skid-steer, 990 x 571 mm, 56.6 kg. Clearpath's control limits: 1.0 m/s, 115 °/s (2.0 rad/s), 3.0 m/s², 6.0 rad/s². |
| `pal_tiago_base` | TIAGo++'s base (PAL Robotics, from the MuJoCo Menagerie, Apache-2.0), for the `tiago` robot to ride: 63.5 kg, 0.381 m/s and 98 °/s from its wheels' limits, `drive: ideal`. Its four omni wheels drive as a diff-drive: no sideways motion. |

## Configuration

```json
{
  "name": "rover",
  "api": "rdk:component:base",
  "model": "viam-labs:mujoco-sim:base",
  "frame": { "parent": "world" },
  "attributes": {
    "world": "sim-world",
    "asset": "viam_rover"
  }
}
```

A Husky driven through its wheels:

```json
{
  "name": "husky",
  "api": "rdk:component:base",
  "model": "viam-labs:mujoco-sim:base",
  "frame": { "parent": "world" },
  "attributes": {
    "world": "sim-world",
    "asset": "clearpath_husky",
    "drive": "wheels"
  }
}
```

[`examples/mobile-nav/husky-lidar.json`](../../examples/mobile-nav/husky-lidar.json) puts it in a walled
yard with a LIDAR on its top plate, odometry and an overview camera.

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `asset` | string | One of `asset`, `mjcf` | | A bundled base: `"viam_rover"` or `"clearpath_husky"`. |
| `mjcf` | string | One of `asset`, `mjcf` | | Your base's `.xml` (MJCF) or `.urdf` file: absolute, `~`, or relative to this module's `assets/`. |
| `mesh_dir` | string | No | `meshes/` beside the file if it exists, else the file's folder | Where a URDF's meshes are: absolute, `~`, or relative to the file. `package://` paths are looked up there by file name. |
| `drive` | string | No | `"ideal"` | `"ideal"` or `"wheels"`; see [Drive modes](#drive-modes). |
| `chassis` | string | No | the file's one top-level body | The chassis body, as named in the file. |
| `wheels` | object | No | inferred | The driven wheel joints, `{"left": ["joint", ...], "right": ["joint", ...]}`, as named in the file. |
| `forward_axis` | string | No | inferred | The chassis's forward axis: `"+x"`, `"-x"`, `"+y"` or `"-y"`. A swerve base's defaults to `"+x"` (ROS): its axles steer, so they can't tell. |
| `kinematics` | string | No | inferred | `"differential"`, `"swerve"` or `"ackermann"`. Swerve when two or more steer hinges are actuated; set it for a swerve file with no actuators. |
| `min_turning_radius_m` | float | With `"ackermann"` | | A car-like base's tightest turn, at the base origin. `SetVelocity` and `SetPower` clamp the yaw rate to \|speed\| ÷ this, a turn with no speed does nothing, sideways motion is rejected, `Spin` fails, and `GetProperties` reports it as the turning radius. The motion is an ideal bicycle model; the wheels don't steer. |
| `wheel_radius_m` | float | No | inferred | Wheel radius in meters. |
| `max_linear_mps` | float | Asset's, else from the file | | Top speed in meters per second; scales `SetPower`. Required when neither the asset nor the wheels' velocity actuators give it. |
| `max_angular_dps` | float | Asset's, else from the file | | Top yaw rate in degrees per second; scales `SetPower`. Same default. |
| `move_timeout_margin_sec` | float | No | `2` | Sim time `MoveStraight` and `Spin` may go without getting closer before they fail as stalled. |
| `planning_geometry` | string | No | `"box"` | What `GetGeometries` serves: `"box"`, one box around the chassis's collision geoms; `"mesh"`, their convex hulls as one mesh. |
| `position` | [x, y, z] | No | `[0, 0, 0]` | Placement in meters, used when no frame is set. |
| `orientation_wxyz` | [w, x, y, z] | No | | Orientation, used when no frame is set. |
| `orientation_rpy_deg` | [r, p, y] | No | | Same as roll, pitch, yaw in degrees; `orientation_wxyz` wins if both are set. |

A base carrying a robot or an arm keeps its own mass and yaw inertia: the
ideal drive is sized from the base's file alone. TIAGo's 28 kg upper body
(three times the base's yaw inertia) still drives and turns within its move
timeouts; a much heavier load may lag.

The frame's `parent` must be `world`. The base's frame is on the floor under
the chassis origin, +Y forward, +Z up, as in Viam's base frame, whatever axes
the file uses: a ROS base (+X forward) is turned a quarter turn left to fit.
Cameras, LIDARs and odometry all use this frame.

## Drive modes

- **`ideal`** (default). The chassis rides x and y slides and a yaw hinge,
  driven by stiff velocity actuators, so it goes exactly where it is told and
  can't tip, slip or fall. The file's actuators are dropped; the wheels and
  casters collide with nothing and turn by the distance their side travelled.
  The chassis's own geoms still collide: it pushes props and stops at walls.
  **Parked hold:** once the base is idle (stopped, zero velocity, no move or
  `set_true_pose` in progress) and at rest, it holds that pose against external
  forces such as the reaction loads of an arm or waist mounted on it (within
  1 mm and 0.1°). Any new velocity command or move releases the hold, and the
  base parks again where it stops. Applies to swerve bases in ideal drive too. The hold pins the joints, so an IMU on
  the chassis still reads the push as an acceleration (F/m), though the base does not move.
- **`wheels`** (no parked hold: a parked base is held only by its wheel actuators and floor friction). The chassis is free, and each driven wheel has a velocity
  actuator: the file's, or one the module adds with its torque capped at the
  wheel's share of traction (μ × mass × g × radius / wheel count). `SetPower`
  and `SetVelocity` turn the wheels at `(v ∓ ω × track / 2) / radius` and
  nothing more, so a skid-steer base under-turns, as the real one does (the
  Husky turns at about a tenth of the commanded rate). `MoveStraight` and
  `Spin` close the loop on the measured pose: they brake on a ramp into the
  target, `MoveStraight` holds its heading, and the yaw rate gets integral
  feedback, so a slipping base still turns at about the commanded rate. A
  file actuator's `ctrlrange` caps wheel speed, and so can cap how fast a
  skid-steer spins.

  The floor's friction is 1, and MuJoCo uses the larger of two touching
  geoms' frictions unless one has a higher `priority`. To give wheels their
  own friction, set `priority="1"` on their geoms, as the bundled bases do.

In both modes a move succeeds when the base reaches or passes its target
(measured along the starting heading, or in yaw), and fails as stalled when
the remaining distance or angle hasn't shrunk for `move_timeout_margin_sec`
of sim time.

## Swerve

A swerve module is a vertical hinge (the steer) on a body fixed to the
chassis, with one horizontal hinge (the wheel) somewhere below it. A file with
two or more such modules whose steer hinges carry actuators is a swerve base
(a caster's swivel is unactuated, so a caster doesn't count); `kinematics`
says so for a file without actuators.

`SetVelocity` and `SetPower` take `linear.x` (positive: right, the base frame's
+X) as well as `linear.y` and `angular.z`, so it drives sideways, diagonally,
and turning while it does. The two linear speeds are capped together at
`max_linear_mps`. A differential base rejects a nonzero `linear.x`.
`MoveStraight` and `Spin` work as for any base.

Each module steers to its own velocity (the base's plus the yaw rate across
its position from the center), choosing whichever of the wheel's two
directions is the shorter turn and reversing the wheel for the other; a
module that would barely move keeps its angle. In `ideal` drive the steer and
wheel joints are set to match the chassis's motion, as a differential base's
wheels are. In `wheels` drive the steer servos and drive motors move it
through floor friction: each steer servo (the file's position actuator, or one
the module adds) targets its module's angle, and each drive motor (the file's
velocity actuator, or one added as for a differential base) its module's
speed, scaled by how well the module is aligned yet, so the wheels don't fight
while they turn. Moving without turning holds the heading it set off on, as a
swerve drivetrain does; `MoveStraight` and `Spin` close the loop as for any
base. From a standstill the wheels slip for a few tenths of a second. A steer
servo needs damping (`kv`): an undamped one on a light module chatters at
MuJoCo's step and the wheels lose grip.

The speed limits come from the wheels' velocity actuators: the top speed is
ctrl × radius, and the top yaw rate puts the module furthest from the center
at that speed.

## How the file is read

1. **Chassis.** The worldbody's one top-level body (a URDF's root link), or
   `chassis`. Its free joint and its pose in the file are dropped: the frame
   places it. Bodies fixed to it without joints (a URDF's fixed links) count
   as chassis.
2. **Driven wheels.** Hinge joints on bodies attached to the chassis whose
   axle is horizontal. If the file has actuators on joints, only actuated
   hinges count. A caster wheel under a swivel hangs off the swivel, so it
   isn't driven. All axles must be parallel.
3. **Forward.** Axles along the chassis's y mean +X forward (ROS); along x,
   +Y forward (Viam). A base that drives the other way sets `forward_axis`.
4. **Sides, track and radius.** A wheel is on the left when its joint is
   left of the chassis origin; each side needs one. The track is the distance
   between the sides' mean joint positions. The radius is the wheel body's
   cylinder or sphere, else its mesh's furthest point from the axle; all
   wheels must agree within 5%.
5. **Placement.** The chassis is lifted so its lowest collision geom (wheels
   and casters included) touches the floor.
6. **Speeds.** From the attributes, else the asset, else the driven wheels'
   velocity actuators' `ctrlrange` (ctrl × radius, and 2 × ctrl × radius /
   track).

The base logs its mass, wheels, sides, radius, track and forward axis when it
is built. Configuring fails, naming the attribute that fixes it, when the
file isn't `.xml` or `.urdf` or can't be read, a URDF mesh isn't in
`mesh_dir`, there isn't exactly one top-level body (`chassis`), a side has no
wheels or a `wheels` name isn't a hinge joint (`wheels`, with the hinge joints
listed), the axles aren't parallel (`wheels`, with each axle), forward can't be
told (`forward_axis`), a wheel's radius can't be found or the radii disagree
(`wheel_radius_m`), a driven wheel's own actuator isn't a velocity actuator
with `drive: wheels`, or no speed limits are given
(`max_linear_mps`/`max_angular_dps`).

## Your own base

See [Bring your own robot](../bring-your-own-robot.md) for the Husky from
Clearpath's xacro.

## Camera on the rover

A camera framed on the rover with no orientation looks along the rover's +Z,
straight up. To look forward, rotate the camera -90 degrees about X, which turns
its +Z (forward) to the rover's +Y and its +Y (image down) to the rover's -Z.
This one sits 120 mm ahead of the origin and 150 mm up:

```json
{
  "name": "rover-cam",
  "api": "rdk:component:camera",
  "model": "viam-labs:mujoco-sim:camera",
  "frame": {
    "parent": "rover",
    "translation": { "x": 0, "y": 120, "z": 150 },
    "orientation": {
      "type": "quaternion",
      "value": { "w": 0.7071068, "x": -0.7071068, "y": 0, "z": 0 }
    }
  },
  "attributes": { "world": "sim-world" }
}
```

## Supported API

| Method | Notes |
|---|---|
| `MoveStraight` | Returns when the base has gone the distance; a zero distance returns at once, and a zero velocity is rejected. Fails as stalled (see [Drive modes](#drive-modes)), and when stopped, superseded, reset or closed. |
| `Spin` | Same as `MoveStraight`, for an angle: a zero angle returns at once and a zero velocity is rejected. |
| `SetVelocity` | `linear.y` in mm/s and `angular.z` in degrees/s, and for a swerve base `linear.x` (right) in mm/s; other axes are ignored. Clamped to the maxima. |
| `SetPower` | `linear.y`, `angular.z` and (swerve) `linear.x`, each in [-1, 1] of the maxima. |
| `Stop` | Stops the base. |
| `IsMoving` | True while the base is commanded to move or is moving. |
| `GetProperties` | Width is the track, 0 turning radius, wheel circumference 2π × radius (Rover: 0.356 m and 0.381 m; Husky: 0.555 m and 1.037 m). |
| `GetGeometries` | One box around the chassis's collision geoms, not the wheels or casters, in the base's frame (Rover: 260 x 300 x 100 mm, centered 80 mm up). With `planning_geometry` `"mesh"`, those geoms' convex hulls (a primitive tessellated) as one mesh instead. |
| `DoCommand` | `{"command": "get_true_pose"}` returns `{"pose": {"x", "y", "z", "theta"}}`: the base frame's true pose in the world frame, read from the physics rather than odometry, in millimetres and degrees. For checking a SLAM or odometry estimate against ground truth. `{"command": "set_true_pose", "x", "y", "theta"}` (mm, mm, degrees, the `get_true_pose` convention) puts the base there at rest, cancels any move and leaves odometry alone; it returns the new true pose. The jump ignores collisions: a pose overlapping a wall or prop leaves the base in penetration, and props resting on the base stay behind. For resetting test runs to random start poses. |
