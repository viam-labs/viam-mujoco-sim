# Model viam-labs:mujoco-sim:lidar

A 2D LIDAR, like the rplidar module, or a multi-channel 3D one: it ray-casts a
scan and serves it as a point cloud. It is a camera that returns only point
clouds.

## Configuration

```json
{
  "name": "lidar",
  "api": "rdk:component:camera",
  "model": "viam-labs:mujoco-sim:lidar",
  "frame": {
    "parent": "rover",
    "translation": { "x": 0, "y": 0, "z": 160 }
  },
  "attributes": {
    "world": "sim-world"
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `range_min_m` | float | No | `0.15` | Nearer hits are dropped. |
| `range_max_m` | float | No | `12` | Farther hits are dropped. |
| `range_noise_m` | float | No | `0` | Standard deviation of Gaussian noise on each hit's range, in meters. Real lidars are about `0.01`. Set it for nav-stack SLAM: it drops a scan identical to the last one as a frozen driver, so an exact lidar on a still robot maps nothing. |
| `seed` | int | No | `0` | Noise generator seed, 0 or more. |
| `angular_resolution_deg` | float | No | `1` | Ray spacing, 0.1 to 360. Rays are spread evenly round the full circle. |
| `channels` | int | No | `1` | Rings of rays, 1 to 128. More than 1 makes a 3D LIDAR. |
| `vertical_fov_deg` | [min, max] | No | `[0, 0]` | The lowest and highest ring's elevation in degrees above the scan plane, each within ±90. Rings are spread evenly between them; one ring uses the midpoint. |
| `position` | [x, y, z] | No | `[0, 0, 0.2]` | Placement in meters, used when no frame is set. |
| `orientation_wxyz` | [w, x, y, z] | No | | Orientation, used when no frame is set. |
| `orientation_rpy_deg` | [r, p, y] | No | | Same as roll, pitch, yaw in degrees; `orientation_wxyz` wins if both are set. |

The frame's `parent` is `world`, a mujoco-sim base or an arm. Like the camera,
it can't be framed on a gripper or another camera. The scan plane is the
frame's XY plane, and ray 0 points along +X. A mounted LIDAR never sees the
body it is mounted on (a base's chassis or an arm's last link) or anything
attached below it, such as a base's wheels and casters or a gripper.

A 3D LIDAR, like a 16-channel unit with a 30° vertical field of view:

```json
"attributes": {
  "world": "sim-world",
  "channels": 16,
  "vertical_fov_deg": [-15, 15],
  "angular_resolution_deg": 0.4,
  "range_max_m": 100
}
```

A scan casts `channels` × (360 / `angular_resolution_deg`) rays, at most
65,536 (a config error above that). The scan runs on the sim thread: about
65,000 rays take about 3.4 ms on a rover, longer where many rays hit meshes.

## Supported API

| Method | Notes |
|---|---|
| `GetPointCloud` | Binary PCD with `x y z` in meters, in the LIDAR's frame. `z` is 0 for a 2D LIDAR. Only hits are included. |
| `GetProperties` | `supports_pcd` is true. |
| `GetImages` | Not supported. |
