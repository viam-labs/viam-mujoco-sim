# Mobile navigation

## Mobile base, SLAM and navigation

A simulated rover can map its world and navigate it with
[`viam-labs:nav-stack`](https://github.com/viam-labs/nav-stack), as a real Viam
Rover does. Viam's builtin motion service no longer plans for bases
(`MoveOnMap` and `MoveOnGlobe` were removed from RDK in late 2025), and the
builtin navigation service is GPS-only, so nav-stack is the path. It takes a
2D scan: keep the LIDAR's `channels` at 1.
[`examples/mobile-nav/rover-nav.json`](rover-nav.json) is the complete config
these steps build.

nav-stack reads three things from the sim: the LIDAR's point clouds, the
movement sensor's velocities, and the base's `SetVelocity`. It takes the
LIDAR's mount from the frame system and the rover's footprint from the base's
`GetGeometries` box.

### 1. Build the scene

1. A world with walls and obstacles as
   [obstacle](../../docs/models/obstacle.md) components, like the 3 m
   pen in the example, so they're in the frame system and the 3D scene viewer
   too. Keep them tall enough for the LIDAR's scan plane to hit.
2. A `viam-labs:mujoco-sim:base` framed on `world`.
3. A `viam-labs:mujoco-sim:lidar` framed on the rover, above the chassis
   (`translation.z` over 130 mm; the example uses 160).
4. A `viam-labs:mujoco-sim:movement_sensor` with `base` set to the rover. Give
   it some wheel odometry error, or SLAM has nothing to correct. The example
   uses `linear_scale_error: 0.01`, `wheel_mismatch: 0.001` and
   `track_scale_error: -0.01`, plausible for a real wheeled robot (see
   [movement_sensor](../../docs/models/movement_sensor.md#how-the-errors-are-applied)).

An overhead `viam-labs:mujoco-sim:camera` aimed at the pen (with `target`) is a
handy way to watch the rover drive.

### 2. Add nav-stack

Add the module from the registry:

```json
{ "type": "registry", "name": "viam-labs_nav-stack", "module_id": "viam-labs:nav-stack", "version": "latest" }
```

- **Linux:** the registry build is `linux-any`. Its first-run script creates a
  venv with `python3 -m venv`, which needs the host's `python3.X-venv` package
  (`apt install python3.12-venv` on Ubuntu 24.04). Without it the first run
  fails and keeps failing, and viam-server holds back every config change
  until it succeeds. Install the package, then remove the module's partial
  `.venv` (or the module from the config and add it back).
  [viam-labs/nav-stack#100](https://github.com/viam-labs/nav-stack/pull/100)
  makes the first run install the package and recover on its own.
- **macOS:** the registry build runs on darwin/arm64 too (`latest`, 1.1.47 on
  2026-11-12, checked on a MacBook); no local checkout needed.

`latest` resolves to nav-stack's newest stable release. Its typed Navigation
methods (such as `GetNavigationStatus`) may be newer than that release; the
`DoCommand` interface below works on all of them.

### 3. Configure SLAM and navigation

```json
"services": [
  {
    "name": "slam",
    "api": "rdk:service:slam",
    "model": "viam-labs:nav-stack:slam",
    "attributes": {
      "base": "rover",
      "movement_sensor": "odometry",
      "lidar": "lidar",
      "movement_sensor_yaw_deg": 0,
      "mode": "mapping",
      "maps_dir": "/tmp/nav-maps",
      "active_map": "rover-pen"
    }
  },
  {
    "name": "nav",
    "api": "rdk:service:navigation",
    "model": "viam-labs:nav-stack:navigation",
    "attributes": { "slam_service": "slam", "base": "rover" }
  }
]
```

- `movement_sensor_yaw_deg: 0` is deliberate. This sensor already reports
  base-frame velocities (+Y forward), which nav-stack reads correctly; left
  out, nav-stack would take a yaw from the sensor's frame, if it has one, and
  rotate them a second time.
- `maps_dir` must be writable by viam-server; nav-stack creates it.
- Add a `viam-labs:nav-stack:nav-camera` component (`"navigation": "nav"`) to
  watch the map, plan and pose. It draws once nav-stack is localizing on a map;
  while mapping it shows a blank frame.
- nav-stack logs that the LIDAR "has no get_laser_scan; using get_point_cloud"
  once, on its first scan. That's expected: `get_laser_scan` is a MiR-specific
  shortcut, and point clouds are all the sim needs.

### 4. Record a map

With `mode: mapping`, nav-stack maps whenever the rover moves; drive it from
the base's control card in the Viam app or from the SDK. In the example pen, one
lap of driving out to four points and spinning a full turn at each (0.3 m/s,
45 °/s) takes about 80 s and maps every wall and both boxes. Then save the map
and switch to localizing on it:

```python
from viam.services.slam import SLAMClient

slam = SLAMClient.from_robot(robot, "slam")
await slam.do_command({"command": "save_map"})
await slam.do_command({"command": "start_localizing", "map": "rover-pen"})
```

To map again from scratch, call the world's `reset` (the rover returns to its
spawn pose and its odometry zeroes), then
`{"command": "start_mapping", "map": "<new name>"}`. Otherwise avoid `reset`
mid-session: nav-stack sees the teleport as a jump in the middle of its map.

### 5. Navigate

```python
from viam.services.navigation import NavigationClient

nav = NavigationClient.from_robot(robot, "nav")
await nav.do_command({"command": "navigate_to_point", "x": -1.1, "y": 0.9})
status = await nav.do_command({"command": "get_status"})  # "state": "succeeded" when done
```

- Goals are in nav-stack's map frame (meters), not MuJoCo's world frame. The
  map's origin is where mapping started, and its +X is the rover's forward
  there. Read the rover's map pose from `slam.get_position()` (millimetres and
  degrees, as Viam poses are).
- Keep goals clear of walls and obstacles by the rover's half-width plus
  nav-stack's `clearance_m` (0.13 + 0.2 m by default). A goal inside that band
  can't be reached, and nav-stack keeps trying rather than failing it.
- Heading error is what SLAM corrects. The example's odometry is about 1°
  off in heading after the mapping lap. A `heading_drift_dps` of 0.5 °/s,
  about 40° over the same lap, smears the walls into rotated copies. See
  nav-stack's README for tuning.

For a depth camera and bumpers on top of the LIDAR, see
[Mobile obstacle avoidance](#mobile-obstacle-avoidance).

## Mobile obstacle avoidance

[`examples/mobile-nav/rover-avoid.json`](rover-avoid.json) is the rover-nav pen
with three layers of sensing, each catching what the one before misses:

- **LIDAR** (`lidar`, scan plane 160 mm up): the walls and the two boxes. It
  maps the pen and localizes the rover.
- **Depth camera** (`depth-cam`, 110 mm up at the rover's nose, pitched 15
  degrees down): an 80 mm tall `crate` prop between the spawn and the goal,
  under the LIDAR's plane. nav-stack takes it as a second scan source with
  `obstacles_only`, so it marks obstacles for the planner but stays out of
  SLAM.
- **Bumpers** (`bumper-left` and `bumper-right`,
  [range_sensor](../../docs/models/range_sensor.md)s 80 mm up, angled 5
  degrees out and 12 up): a `surprise` box dropped closer than the planner
  reacts. The script, not nav-stack, acts on them.

[`examples/mobile-nav/rover-avoid-lidar.json`](rover-avoid-lidar.json) is the
same cell without the depth camera, to show what the LIDAR alone misses. Both
add a world-framed `scene-cam` to watch the rover in the app, and `nav-view`
(a nav-stack nav-camera; it doesn't draw the depth camera's obstacles).
[`examples/mobile-nav/rover_avoid.py`](rover_avoid.py) runs the trips:

```sh
uv run python examples/mobile-nav/rover_avoid.py <machine address> <api key id> <api key> [--run map|blind|depth|surprise ...]
```

- `map` resets the world, deletes the old map and drives a lap of the pen
  while nav-stack maps it, then saves the map.
- `depth` sends the rover from the spawn to a goal 1.2 m ahead, past the crate.
- `surprise` is `depth` with the box dropped 0.25 m ahead of the rover once it
  is 0.5 m from the spawn; after the bumper stop the box is taken away again.
- `blind` is the `depth` trip on the LIDAR-only config; the script leaves the bumpers off for it, so it shows what the lidar alone misses.

Each config maps first: with `rover-avoid.json` loaded the script runs `map`,
`depth`, `surprise`; with `rover-avoid-lidar.json`, `map`, `blind`. After a
config switch SLAM restores a stale pose, so the second config maps again
rather than trust it. `--run` picks runs; one that needs the other config is
refused. SLAM's `mode` is `mapping` in both configs (in `localizing` mode
nav-stack's SLAM won't start without a saved map); every trip calls
`start_localizing` and seeds the pose at the spawn itself.

The bumpers arm only while more than 0.5 m of route remains: the goal is
0.28 m from the north wall, and the pitched-up bumpers see the wall. Armed,
the script polls them at 20 Hz; a reading under 0.3 m suspends nav, then
stops the base. Once both read 0.4 m or more for 1 s it resumes. A hit nearer
than `range_min_m` reads `range_min_m`, so a box touching the rover still
stops it.

nav-stack reports `succeeded` even after pushing the crate out of the way, or
at a goal it snapped up to 0.5 m from where it was asked, so the script
checks the props (`get_prop_pose`; one that moved more than 20 mm was hit)
and the rover's odometry distance to the goal (reached within 300 mm).

On a MacBook (viam-server v1.16.0, nav-stack 1.1.47):

| Run | Runs | nav-stack | Goal | Props moved | Bumper stops |
|---|---|---|---|---|---|
| `map` | | 84 s lap | | | |
| `depth` | 3 | succeeded in 16-25 s | reached, 209-270 mm off | nothing | none |
| `surprise` | 3 | succeeded in 21-30 s | reached, 229-262 mm off | nothing; the dropped box 0 mm | one, at 0.20-0.21 m |
| `blind` | 2 | succeeded in 6 s | "reached", 228-238 mm off, through the crate | crate pushed 644-654 mm | off |

The goal offsets are within nav-stack's 0.25 m goal tolerance. In a dry run
nav-stack with the depth camera alone also stopped about 0.6 s after a box
dropped 0.25 m ahead; the bumpers act first, on their next poll.

Tuning notes:

- A `camera_optical` cloud needs an explicit `mount` with `pitch` on its
  `lidars` entry: nav-stack ignores the frame system's orientation for it.
- `clearance_m` is 0.1. At the default 0.2 the crate's no-go band (the rover's
  half-width, 0.13 m, plus the clearance) swallows the start or the goal.
- `start_mapping` continues an existing map; `delete_map` first to map again.
- After a world `reset`, `start_localizing` restores the last trip's end pose;
  `set_initial_pose` with `"refine": true` puts it back at the spawn.
- The sim camera serves depth only with `"depth": true`, at half its
  resolution by default.
