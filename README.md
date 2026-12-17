# viam-mujoco-sim

A [Viam](https://www.viam.com) module that simulates robots in
[MuJoCo](https://mujoco.org): arms and grippers (finger and suction), mobile
bases, arms mounted on bases, RGB-D cameras, 2D and 3D LIDAR, odometry, IMUs,
wrist force-torque sensors, obstacles, and a workcell kit (conveyors, parcel
spawners, photo-eyes, scales). Bundled
robots cover common hardware, and your own MJCF or URDF models load the same
way. Viam's motion planner, 3D scene viewer and SDKs work with it, and
components are placed with the standard Viam frame.

Physics runs on the CPU and the module is a few tens of MB, so it runs on a Mac
as well as on Linux. Cameras render offscreen with OpenGL: CGL on macOS, EGL
(the GPU) on Linux.

## Models

| Model | API | What it does |
|---|---|---|
| [`viam-labs:mujoco-sim:world`](docs/models/world.md) | `generic` | Owns the scene, props and step loop. Configure exactly one. |
| [`viam-labs:mujoco-sim:arm`](docs/models/arm.md) | `arm` | A UFactory Lite6, a UR5e, or your own MJCF or URDF arm, placed by its frame on the world or a base, with joint control. |
| [`viam-labs:mujoco-sim:gripper`](docs/models/gripper.md) | `gripper` | The Lite6's gripper, a Robotiq 2F-85 or ePick, or your own MJCF or URDF gripper, on an arm or a gantry. |
| [`viam-labs:mujoco-sim:gantry`](docs/models/gantry.md) | `gantry` | An XYZ Cartesian gantry generated from its travel, planned by the motion service like an arm. |
| [`viam-labs:mujoco-sim:rail`](docs/models/rail.md) | `gantry` | A one-axis floor rail an arm stands on and rides (a 7th axis), planned with the arm by the motion service. |
| [`viam-labs:mujoco-sim:camera`](docs/models/camera.md) | `camera` | An RGB-D camera placed by its frame, on the world or an arm's or gantry's end effector. |
| [`viam-labs:mujoco-sim:base`](docs/models/base.md) | `base` | A Viam Rover, a Clearpath Husky, TIAGo++'s base, or your own MJCF or URDF base; ideal motion or driven through its wheels. |
| [`viam-labs:mujoco-sim:lidar`](docs/models/lidar.md) | `camera` | A 2D or 3D LIDAR on the world, a base or an arm; point clouds only. |
| [`viam-labs:mujoco-sim:movement_sensor`](docs/models/movement_sensor.md) | `movement_sensor` | Wheel odometry for a mujoco-sim base, with optional drift. |
| [`viam-labs:mujoco-sim:imu`](docs/models/imu.md) | `movement_sensor` | An IMU on the world, a base or an arm: orientation, angular velocity and acceleration, with optional noise. |
| [`viam-labs:mujoco-sim:force_torque`](docs/models/force_torque.md) | `sensor` | A wrist force-torque sensor at an arm's flange, with optional noise. |
| [`viam-labs:mujoco-sim:obstacle`](docs/models/obstacle.md) | `generic` | A fixed box, sphere, capsule or mesh that Viam's motion planner also sees. |
| [`viam-labs:mujoco-sim:robot`](docs/models/robot.md) | `generic` | A robot file with several limbs, such as the bundled ALOHA bimanual cell or TIAGo++'s torso, arms and head on its base; each limb is a mujoco-sim arm. |
| [`viam-labs:mujoco-sim:scene`](docs/models/scene.md) | `generic` | An MJCF scene file placed by its frame: simulated, planned against, and its free bodies movable as props. |
| [`viam-labs:mujoco-sim:world_state`](docs/models/world_state.md) | `world_state_store` | Streams movable props, parcels, and the conveyor and scale shapes to the Viam app's 3D scene viewer. |
| [`viam-labs:mujoco-sim:conveyor`](docs/models/conveyor.md) | `motor` | A belt conveyor that carries parcels by friction. |
| [`viam-labs:mujoco-sim:spawner`](docs/models/spawner.md) | `sensor` | Feeds box parcels of random classes onto a conveyor; `box-detect` compatible. |
| [`viam-labs:mujoco-sim:photo_eye`](docs/models/photo_eye.md) | `sensor` | A through-beam photo-eye that counts what passes. |
| [`viam-labs:mujoco-sim:range_sensor`](docs/models/range_sensor.md) | `sensor` | An ultrasonic or time-of-flight range sensor: the nearest hit in a cone. |
| [`viam-labs:mujoco-sim:scale`](docs/models/scale.md) | `sensor` | A platform scale. |
| [`viam-labs:mujoco-sim:sensor`](docs/models/sensor.md) | `sensor` | The sensors an MJCF file declares (touch, joint, frame, force...) as readings. |

## Getting started

Add the components in the Viam app; it adds the module to your machine's config
for you. In JSON, the module entry is:

```json
{
  "type": "registry",
  "name": "viam-labs_mujoco-sim",
  "module_id": "viam-labs:mujoco-sim",
  "version": "latest"
}
```

Configure one world first, then the arm, gripper and cameras, each naming the
world. [`examples/pick/lite6-pick.json`](examples/pick/lite6-pick.json) is a complete
pick cell to start from. [`examples/`](examples/README.md) has a cell for each kind of task, each with
its config, task script and walkthrough: vision pick, gantry sort, conveyor pick, parcel sorting,
de-palletizing, machine tending on a rail, mobile navigation and obstacle avoidance, mobile
manipulation, the ALOHA bimanual handover and a TIAGo++ semi-humanoid. To model your own hardware, see
[Bring your own robot](docs/bring-your-own-robot.md).

## Build a cell with an agent

The `mujoco-sim` plugin in this repo, for Claude Code and Codex, builds a cell
from a description: it creates a Viam machine, writes its config, runs
viam-server on your computer, and runs and checks a pick-and-place task until
it works.

You need `viam-server`, the `viam` CLI (`viam login`) and `uv`. Install the
plugin from Viam's marketplace,
[viam-agentic-kit](https://github.com/viamrobotics/viam-agentic-kit), which
lists it from this repo's `plugin/` folder:

```sh
claude plugin marketplace add viamrobotics/viam-agentic-kit
claude plugin install mujoco-sim@viam
```

or, in Codex:

```sh
codex plugin marketplace add viamrobotics/viam-agentic-kit
codex plugin add mujoco-sim@viam
codex mcp login viam
```

and ask, from any directory: "Build a mujoco-sim cell where a UR5e picks a
block from a table into a bin behind a low wall." The skill uses the Viam MCP
server, which signs you in to Viam the first time.

This repo's own marketplace (`mujoco-sim@viam-mujoco-sim`) still works, but
install from one marketplace, not both: two installs list the skill twice. To
switch, remove the old install first, in Claude Code or in Codex:

```sh
claude plugin uninstall mujoco-sim@viam-mujoco-sim && claude plugin marketplace remove viam-mujoco-sim
codex plugin remove mujoco-sim@viam-mujoco-sim && codex plugin marketplace remove viam-mujoco-sim
```

## Things to know

- **Config edits reset the cell.** viam-server rebuilds a module resource on any
  config change (close, then new). Editing an arm attribute sends the arm back
  to home and reopens its gripper. Editing the world rebuilds every component
  that depends on it. A move in flight fails with
  `arm '<name>' was closed (removed or reconfigured)`. Leave the config alone
  during a run.
- **Parcels and props are invisible to the planner.** Pass the ones that matter
  to `motion.move` as `WorldState` obstacles, read with `get_parcels` or
  `get_prop_pose`, as `parcel_sort.py` and `depalletize.py` do.
- **Fixed props and obstacles never move.** `set_prop_pose` and `park_props`
  reject them, and `reset` leaves them where they are. Non-fixed props keep
  their pose across world edits; use `park_props` or `reset`. One exception:
  a prop that only fell, with nothing pushing, carrying or placing it since it
  landed, goes back to its spawn pose when a resource added later (a scene, an
  obstacle, a conveyor) would have caught it. So props may rest on surfaces that
  viam-server builds after the world. It stays put, with a warning, if the new
  resource overlaps its spawn pose.
- **No cylinder obstacles yet.** Viam's geometry API has no cylinder ([viamrobotics/api#894](https://github.com/viamrobotics/api/pull/894)), so use a capsule or box for a round post. Cylinder props work and appear in the scene viewer as meshes.
- **First load of a mesh is slow.** CoACD can take seconds to minutes on a dense mesh, and the whole module is unresponsive meanwhile. viam-server gives a resource about a minute (`VIAM_RESOURCE_CONFIGURATION_TIMEOUT`). If a mesh obstacle times out, RDK builds its frame without geometry and **the planner plans straight through it** until the next reconfigure. Decimate heavy CAD first (a few thousand triangles is plenty) or raise the timeout. The result is cached in the module's data dir, so restart once the log says "decomposed … into N convex pieces".
- **Mesh obstacles are missing from the `FrameSystemConfig` API.** RDK can't serialize a model built from geometries, so that call leaves them out (it blanks the part). The planner and the 3D scene viewer still see them (checked on viam-server v1.15).
- **Mesh and texture URLs are downloaded once** (they share the module's mesh cache). To pick up a changed file, change the URL (e.g. add `?v=2`).
- **A scene's mesh is one convex hull.** MuJoCo collides a mesh as its convex hull and the planner gets the same hull, so a whole cell exported as one mesh blocks the workspace. Split it into convex parts first.
- **Scene doors and drawers are planned where they start.** A hinged or sliding part that moves during a run stays at its starting pose for the planner.
- **Textures are for cameras.** The 3D scene viewer draws props and obstacles in their `color`. Spawner parcels take no texture. Images larger than 2048 px are scaled down.
- **Viam's planner collides meshes as surfaces.** A link entirely inside a piece, or a step that jumps past a thin wall, isn't caught. Keep walls at least 5 mm thick.
- **Arm self-collision is partial.** Link pairs touching at home are excluded,
  and the bundled Lite6 also excludes its wrist-link pairs, whose convex hulls
  overlap at reachable wrist angles. The gripper and links 3–6 still collide
  with the base and shoulder, which Viam's planner can't see.
- **Place components relative to `world`, or ride a base.** A base's frame
  must have parent `world`; a robot's is `world` or a base; an arm's is
  `world` or a base, or for a limb its robot or another arm of it; the
  gripper's is its arm; a camera's, LIDAR's or IMU's is `world` or another mujoco-sim
  component; a force-torque sensor's is its arm.
- **The frame system doesn't follow a base.** RDK keeps a base at its
  configured pose; it doesn't know the sim base has driven. Planning in the
  base's (or a carried arm's) frame stays right, but world-frame geometry
  (obstacles framed on `world`, world state store entries, imported
  geometry) is placed relative to the base's configured pose, so after a
  drive the planner sees it in the wrong place relative to the arm. The 3D
  scene view uses the same frame system: it draws the base and arm at their
  configured pose and props where they really are, so a held block appears a
  drive's length from the gripper. Keep world obstacles out of the arm's
  reach from the base's configured pose, and give the planner the real ones
  in the base's frame, as [`examples/mobile-pick/mobile_pick.py`](examples/mobile-pick/mobile_pick.py)
  does.
- **Base motion is ideal unless you ask for wheels.** With the default
  `drive: ideal` a base drives exactly as commanded, can't tip over, and
  contacts stop it. With `drive: wheels` it slips and skids like the real
  thing, but the movement sensor still reads its true motion: odometry errors
  are set by attributes (wheel size, wheel mismatch, track width), not by
  wheel slip.
- **A LIDAR scan is one instant.** All rays sample the same sim step, unlike a
  spinning sensor whose points span a rotation.
- **Depth is ideal.** It has no noise, holes or minimum range, unlike a real
  depth sensor. On macOS, MuJoCo warns that depth accuracy is limited; at 1 m
  it is still within 1 mm.
- **Kinematics are vendored.** `GetKinematics` serves the bundled arm's file
  (`assets/ufactory_lite6/lite6_kinematics.json` from
  viam-ufactory-xarm@73551eac, `assets/universal_robots_ur5e/ur5e_kinematics.json`
  from universal-robots@3baa567d). The `kinematics_url` attribute overrides it.
- **One-actuator grippers only.** A gripper is driven by one actuator (a jaw,
  or a suction cup's `<adhesion>`); grippers with more than one aren't supported.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 itself; 3.12 only, since BAM requires <3.13),
`make`, and `viam-server` for running on a machine.

```sh
make run.sh   # the entrypoint is generated, see Makefile
```

Point a machine's config at `run.sh` as a local module (see
`examples/pick/lite6-pick.json`), start `viam-server`, then drive it with any Viam
client.

## Develop

```sh
make test
make lint
```

Tests run real MuJoCo; there is no mock backend. Tests use OSMesa on Linux
(`apt install libosmesa6`); macOS uses CGL.

The Lite6, UR5e and 2F-85 models are vendored from
[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(`assets/ufactory_lite6` and `assets/universal_robots_ur5e`, BSD-3-Clause;
`assets/robotiq_2f85`, BSD-2-Clause). See `NOTICE`.

To release, push a plain-semver tag such as `0.1.1`; the deploy workflow builds
and publishes it. Before tagging, bump `MODULE_VERSION` in
`plugin/skills/mujoco-sim-cell/SKILL.md` to the new tag (and the plugin's
`version` in `plugin/.claude-plugin/plugin.json`, without which Claude Code
leaves existing installs as they are); the deploy
workflow refuses a tag the skill doesn't pin. If it does, delete the tag
(`git push --delete origin <tag>; git tag -d <tag>`), commit the bump, and tag again.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party
material.
