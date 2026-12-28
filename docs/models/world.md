# Model viam-labs:mujoco-sim:world

Owns the MuJoCo scene: the floor, lighting, props and the step loop. Configure
exactly one; every other component names it in its `world` attribute, so
viam-server starts it first. Sim time is paced to wall time by default.

## Configuration

```json
{
  "name": "sim-world",
  "api": "rdk:component:generic",
  "model": "viam-labs:mujoco-sim:world",
  "attributes": {
    "props": [
      {
        "name": "pick_block",
        "size": 0.0313,
        "position": [0.3, 0, 0.02],
        "mass": 0.03,
        "color": [1, 0, 0],
        "static_friction": 2.0
      }
    ]
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `physics_dt` | float | No | `0.002` | Physics step in seconds. |
| `real_time` | bool | No | `true` | Pace sim time to wall time. `false` steps as fast as possible. |
| `props` | list | No | `[]` | Movable objects in the scene; see below. |
| `import_geometry` | list | No | `[]` | Names of components, of any module, whose geometry becomes fixed and physical; see [Importing geometry from other modules](#importing-geometry-from-other-modules). |
| `floor_texture` | string | No | | A `.png` or `.jpg` image tiled across the floor: a path, an assets-relative path (the module bundles `textures/concrete.png` and `textures/cardboard.png`) or an https URL. |
| `floor_texture_size` | float | No | `1` | One floor tile's edge in meters. Only with `floor_texture`. |
| `floor_z` | float | No | `0` | Height of the floor in meters, at or below 0. Lower it when the world origin isn't on the floor, as in a twin of a real cell whose origin is the arm base on a table. Not supported with a mobile base. Conveyor, rail and gantry legs still end at z = 0 and float above a lowered floor. |
| `lighting` | object | No | | Lights, headlight, skybox and render quality for cameras; see [Lighting](#lighting). |

Each prop:

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `name` | string | Yes | | Unique prop name, used by the prop commands. `floor` is reserved. |
| `type` | string | No | `"cube"` | `"cube"`, `"sphere"`, `"cylinder"`, `"capsule"` or `"mesh"`. Each fills a box of `size × scale`: a sphere needs a uniform scale; a cylinder's or capsule's diameter is `size × scale[0]` (equal to `scale[1]`) and its height `size × scale[2]`, tip to tip for a capsule. A capsule's height must exceed its diameter (`scale[2] > scale[0]`). |
| `size` | float | No | `0.05` | Width in meters; see `type` for each shape. |
| `mesh`, `threshold` | string, float | No | | `type` `mesh` only: `mesh` is a path, assets-relative path or https URL; `scale` (number or [x, y, z]) scales the vertices and `size` is ignored; mass is split across the convex pieces by volume. `threshold` is the CoACD concavity threshold, 0.01 to 1 (default `0.05`). |
| `scale` | [x, y, z] | No | `[1, 1, 1]` | Per-axis scale of `size`. A `mesh` prop also takes a single number, and scales its vertices instead. |
| `position` | [x, y, z] | No | `[0, 0, 0]` | Spawn position in meters. |
| `orientation_wxyz` | [w, x, y, z] | No | `[1, 0, 0, 0]` | Spawn orientation. |
| `mass` | float | No | `0.05` | Mass in kg. |
| `color` | [r, g, b] | No | `[0.7, 0.7, 0.7]` | RGB, 0 to 1. |
| `texture` | string | No | | A `.png` or `.jpg` image on each face (projected onto a mesh): a path, an assets-relative path or an https URL. Cameras see the image untinted; `color` is still the 3D viewer's colour. |
| `fixed` | bool | No | `false` | A fixed prop never moves. |
| `static_friction` | float | No | `1.0` | Sliding friction, non-negative. |
| `dynamic_friction` | float | No | | Accepted for compatibility; MuJoCo has one sliding coefficient, so it is ignored. |

Props are invisible to Viam's motion planner. For fixed scene geometry the planner should avoid, use [obstacles](obstacle.md).

## Lighting

`lighting` sets how cameras see the scene. Every key is optional; without it
the world has one directional light straight down (the "sun"), MuJoCo's
headlight, shadows, reflections, 4× anti-aliasing and a black sky.

```json
"lighting": {
  "lights": [
    {"type": "directional", "direction": [0.3, 0.2, -1], "color": [1, 0.95, 0.9]},
    {"type": "spot", "position": [0.5, 0, 1.5], "direction": [0, 0, -1], "cutoff_deg": 40, "shadows": false}
  ],
  "headlight": 0.5,
  "skybox": [[0.6, 0.75, 0.9], [0.2, 0.2, 0.25]]
}
```

| Name | Type | Default | Description |
|---|---|---|---|
| `lights` | list | the sun | The world's lights; setting it replaces the sun. `[]` leaves the world unlit except for the headlight and any scene lights. |
| `keep_default_light` | bool | `false` | Keep the sun when a [scene file](scene.md) brings its own lights (it is dropped otherwise). Not with `lights`. |
| `headlight` | float | `1` | Scales the light that follows each camera; 0 or more; `0` turns it off. |
| `skybox` | [[r, g, b], [r, g, b]] | none (black sky) | A gradient sky, top color then bottom, 0 to 1. A skybox from a scene file (or a robot's MJCF) wins (logged). For an image sky, use a scene file. |
| `shadows` | bool | `true` | Shadows on or off; off renders a little faster. |
| `shadow_size` | int | `4096` | Shadow-map resolution, 1 to 16384; higher is sharper. |
| `reflections` | bool | `true` | Reflections on or off; off renders a little faster. |
| `antialias` | int | `4` | Multisample anti-aliasing samples, 0 to 16; 0 or 1 is off. |
| `renderer` | string | `"classic"` | `"classic"`, or `"filament"` (experimental): MuJoCo 4.0's physically based renderer draws camera colour; depth, and so point-cloud geometry, stay classic. See [Filament](#filament). |

Each light:

| Name | Type | Default | Description |
|---|---|---|---|
| `type` | string | `"directional"` | `"directional"` (parallel rays, like the sun), `"spot"` or `"point"`. |
| `position` | [x, y, z] | see description | Meters, in the world frame. A directional light's shadows are cast around its position, so by default it sits 3 m up along its ray through the world origin (`[0, 0, 3]` for a light straight down); set it above the cell when the cell is far from the origin. Other lights, and a directional light that doesn't point down, default to `[0, 0, 3]`. |
| `direction` | [x, y, z] | `[0, 0, -1]` | Where it points; any length but zero. A point light ignores it. |
| `color` | [r, g, b] | `[0.7, 0.7, 0.7]` | 0 to 1; also its brightness. |
| `shadows` | bool | `true` | Whether it casts shadows. |
| `cutoff_deg` | float | `45` | `"spot"` only: the cone's half-angle, up to 90. |

Lights in a robot's MJCF (an arm, gripper or base) don't drop the sun.

### Filament

`"renderer": "filament"` renders camera colour with Filament: metals reflect, shadows are soft, emissive materials glow. Depth comes from the classic renderer from the same camera, so colour and depth line up. It's experimental.

- **Where it runs:** macOS, and Linux with a Vulkan driver. On Ubuntu with an Intel or AMD GPU that's `apt install libvulkan1 mesa-vulkan-drivers`; NVIDIA's driver includes Vulkan. Filament's OpenGL backend needs an X display, so headless Linux uses Vulkan. Classic rendering on Linux needs `libegl1 libegl-mesa0`.
- **Checked at startup:** the module checks once, in a separate process, that Filament can start. Where it can't, the world logs one warning with the reason and renders classic.
- **Settings it uses:** `shadows`, `reflections`, `antialias` and `shadow_size` apply. `headlight` doesn't.
- **Materials and lights:** in the MJCF of a scene file or robot (they aren't `lighting` keys), give materials `metallic` and `roughness` for the difference to show. Leave a light's `intensity` attribute unset: Filament reads it in physical units, and small values render black. Unset, it follows `diffuse`.
- **Coplanar surfaces:** where two surfaces share a plane (a table top at the floor's height), Filament may draw the other one. Keep them a millimeter apart.
- **Trying it:** `examples/render-compare/` renders a cell both ways.

## DoCommand

| Command | Fields | Returns |
|---|---|---|
| `status` | | `{playing, sim_time, real_time_factor, slips, warnings}` |
| `play` / `pause` | | `{"ok": true}` |
| `reset` | | `{"ok": true}`; arms go home and non-fixed props return to their spawn poses. |
| `set_prop_pose` | `prop`, `position`, `orientation_wxyz` | `{prop, position, orientation_wxyz}`; zeroes the prop's velocity. |
| `get_prop_pose` | `prop` | `{prop, pose: {position, orientation_wxyz}}` |
| `park_props` | `props`: list of names | `{poses: {name: {position, orientation_wxyz}}}`; returns props to their spawn poses. |
| `measure` | `prop` | `{prop, size_m: [x, y, z], center_m: [x, y, z], top_z_m}` in the world frame, from the prop's surface points (a mesh's vertices). Handy for a mesh prop, whose size after `scale` isn't in the config and whose origin, the mesh file's, can sit off its middle. |
| `reimport` | | `{imported, from_frame, missing}`: runs `import_geometry` again, replacing the last import. `from_frame` names the imported components whose geometry came from their frame config rather than `GetGeometries`. |
| `pause_at_sim_time` | `sim_time_s` | `{sim_time_s, paused}`, once sim time reaches `sim_time_s`; stepping then stays stopped until the next `pause_at_sim_time` or `resume_sim_time`. |
| `resume_sim_time` | | `{"ok": true}`; steps on with no time to stop at. |

`real_time_factor` is sim seconds per wall second over the last two seconds.
`slips` counts how often the sim fell more than 100 ms behind wall time and
re-anchored. `warnings` holds MuJoCo's warning counts, such as
`mjWARN_BADQACC`.

`pause_at_sim_time` lets a caller step the sim from one sim time to the next
and read it while it stands still. It answers with the sim's time, which is
the first physics step at or after `sim_time_s`, or where the sim already is
if it is past it. A step within half a microsecond short of `sim_time_s`
counts as at it: the sim's clock is a running sum of timesteps, and drifts
by nanoseconds. It answers early, with the time it has reached, when:

- the sim is paused (`paused: true`); it stops at `sim_time_s` once played;
- the sim was reset since the last answer (`paused: true`): it stays at the
  start of the new run, so the caller sees its time went backwards;
- another `pause_at_sim_time` replaced it (`paused: false`).

While stepping is stopped this way, `status` still reports `playing: true`.

```json
{"command": "set_prop_pose", "prop": "pick_block", "position": [0.3, 0.05, 0.02], "orientation_wxyz": [1, 0, 0, 0]}
```

## Importing geometry from other modules

`import_geometry` lists components, of any module, whose geometry becomes fixed
and physical in the scene, so props and parcels rest on a
[`viam:workcell-components`](https://app.viam.com/module/viam/workcell-components)
pallet or bounce off a [`viam:obstacle-pack`](https://app.viam.com/module/viam/obstacle-pack)
obstacle:

```json
"attributes": { "import_geometry": ["pallet", "fence"] }
```

After the world starts, it asks viam-server for each component's geometries
(`GetGeometries`) and its pose in the frame system, and adds every box, sphere
and capsule as a fixed geom named `import/<component>/<label or index>`.
They are not dependencies: viam-server would otherwise rebuild the world, and
reset the sim, whenever one of them changed. A component that isn't there yet
(or a lost connection) is retried every 2 s for 60 s, then logged as an error.
mujoco-sim's own components (already in the scene) are skipped. Run `reimport`
after editing an imported component. When imported geometry first arrives after the world is configured, movable props go back to their spawn poses, so props can rest on it; arms, parcels and props spawned later are left alone.

When a component doesn't implement `GetGeometries`, or returns no box, sphere
or capsule, the import falls back to the `geometry` in that component's
`frame` config, read from the machine's frame system and placed through the
frame's parent and pose, the same as the motion planner does. So the sim
matches what the motion planner sees. Many `viam:workcell-components` models
(`pallet`, `floor-decal`, ...) don't implement `GetGeometries`, and RDK never
asks a motor or sensor for its geometries either, so give those a frame
`geometry`:

```json
{
  "name": "pallet",
  "api": "rdk:component:generic",
  "model": "viam:workcell-components:pallet",
  "attributes": {},
  "frame": {
    "parent": "world",
    "translation": { "x": 900, "y": 0, "z": 0 },
    "geometry": {
      "type": "box",
      "x": 1200, "y": 800, "z": 144,
      "translation": { "x": 0, "y": 0, "z": 72 }
    }
  }
}
```

The geometry's `translation` is its centre in the component's frame: here the
box sits on the floor. A component with neither (no geometries, no frame
geometry) is logged once, right away, as a warning and skipped, with no retry:

```
import_geometry: pallet has no box, sphere or capsule geometry, from GetGeometries or its frame; skipped. Add a box, sphere or capsule geometry to its frame if it should be an obstacle
```

Which `viam:workcell-components` and `viam:obstacle-pack` parts become physical:

| Part | Imported |
|---|---|
| `workcell-components` `pallet`, `floor-decal` and other models without `GetGeometries` | Only with a frame `geometry` (otherwise a warning). |
| `workcell-components` models that report geometries | Yes. |
| `obstacle-pack` `obstacle` | Yes. |
| `obstacle-pack` `obstacle-from-mesh` | No: meshes aren't imported (warning). Use a mujoco-sim [obstacle](obstacle.md) with the mesh instead. |
| Anything whose shape is only in its `frame.geometry` config | Yes, from the frame. |

The import is a snapshot: moving a component later doesn't move its geoms
until `reimport`.
