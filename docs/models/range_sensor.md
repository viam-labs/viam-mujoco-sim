# Model viam-labs:mujoco-sim:range_sensor

An ultrasonic or time-of-flight range sensor, served as a sensor: a cone of
rays cast at the moment you read it, reporting the nearest hit as `distance`
in meters, as RDK's ultrasonic sensor does. A cone catches a thin pole or a
chair leg that a single ray would slip past.

## Configuration

```json
{
  "name": "front-range",
  "api": "rdk:component:sensor",
  "model": "viam-labs:mujoco-sim:range_sensor",
  "frame": {
    "parent": "rover",
    "translation": { "x": 0, "y": 155, "z": 80 },
    "orientation": {
      "type": "quaternion",
      "value": { "W": 0.70323, "X": 0.07391, "Y": -0.07391, "Z": 0.70323 }
    }
  },
  "attributes": { "world": "sim-world", "range_max_m": 1.5 }
}
```

The cone's axis is the frame's +X. A base drives along its +Y, so the example
turns the sensor 90 degrees about Z to face forward, then pitches it up 12
degrees (half the cone plus 2) so its lowest ray stays above level and off the
floor. Mounted level at 80 mm, the default cone's lowest ray would meet the
floor about 0.45 m out, inside `range_max_m`; or use `cone_deg: 0`, a single
ray. The frame's `parent` is `world` or another mujoco-sim component, and the
sensor never sees its parent or anything attached below it, so it can sit
inside a rover's shell.

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `cone_deg` | float | No | `20` | Full cone angle, at least 0 and under 180. `0` is a single ray along +X. |
| `rings` | int | No | `2` | Rings of rays around the axis ray. Ring `i` (1 to `rings`) sits at `i / rings * cone_deg / 2` off the axis. |
| `rays_per_ring` | int | No | `8` | Rays per ring, evenly spaced around the axis, the first toward the frame's +Y. |
| `range_min_m` | float | No | `0.02` | Nearer hits read as `range_min_m`: too close to measure. |
| `range_max_m` | float | No | `4` | Farther hits are ignored; the reading when nothing is hit. |

## Supported API

| Method | Notes |
|---|---|
| `GetReadings` | `distance`: meters to the nearest hit across the cone; `range_min_m` if something is nearer than that; `range_max_m` if nothing is hit. |
| `DoCommand` | None; returns `{}`. |
