# Model viam-labs:mujoco-sim:camera

An RGB-D camera rendered offscreen. Place it on the world with its standard
frame and aim it at a point with `target`, or mount it on an arm's (or a
gantry's) end effector by making the arm (or gantry) its frame parent.

## Configuration

```json
{
  "name": "scene-cam",
  "api": "rdk:component:camera",
  "model": "viam-labs:mujoco-sim:camera",
  "frame": {
    "parent": "world",
    "translation": { "x": 1200, "y": 1200, "z": 1000 }
  },
  "attributes": {
    "world": "sim-world",
    "target": [0.3, 0, 0.15],
    "width": 1280,
    "height": 720
  }
}
```

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `target` | [x, y, z] | No | `[0, 0, 0]` when nothing sets the orientation | Point to aim at, in meters. Overrides the frame's orientation. |
| `fov_deg` | float | No | `60` | Vertical field of view, between 0 and 180. |
| `width` | int | No | `640` | Image width in pixels. |
| `height` | int | No | `480` | Image height in pixels. |
| `near_m` | float | No | MuJoCo's: 1% of the scene's size | Near clip plane in meters. In a big scene (a room) the default is several centimeters, so a camera next to what it must see (a wrist camera's palm) clips it: set a few millimeters. |
| `position` | [x, y, z] | No | `[1, 1, 1]` | Placement in meters, used when no frame is set. |
| `orientation_wxyz` | [w, x, y, z] | No | | Orientation, used when no frame is set. |
| `orientation_rpy_deg` | [r, p, y] | No | | Same as roll, pitch, yaw in degrees; `orientation_wxyz` wins if both are set. |

The frame's `parent` is `world` or another mujoco-sim component: an arm's end
effector or a base. A frame orientation is read in Viam's camera convention:
+Z forward, +Y down.

## Wrist camera

With an arm as its frame parent, the camera rides that arm's end effector, and
its frame is relative to the end-effector frame the frame system uses. With no
orientation it looks along the tool axis. `target` is rejected, because it
names a fixed point in the world. This one sits 60 mm to the side of the jaws
and 30 mm down the tool axis:

```json
{
  "name": "wrist-cam",
  "api": "rdk:component:camera",
  "model": "viam-labs:mujoco-sim:camera",
  "frame": {
    "parent": "pick-arm",
    "translation": { "x": 0, "y": 60, "z": 30 }
  },
  "attributes": { "world": "sim-world", "fov_deg": 70, "depth": true }
}
```

Mount it on the arm, not the gripper: the module doesn't know the gripper
frame's offset. Until the arm is configured, the camera's methods return an
error saying the camera is not in the scene.

## Supported API

| Method | Notes |
|---|---|
| `GetImages` | A JPEG named `color` and, with `depth`, a `depth` image in Viam's raw depth format (millimeters, 0 where nothing is in view): RDK's RGB-D names, as a RealSense serves and vision modules such as detections-to-segments expect. Both come from the same sim step. `filter_source_names` picks either one; the component's name also picks the colour image (it was that image's name before 0.13.0). Raw depth is uncompressed, 2 bytes a pixel: 150 KB a frame at the default 320 x 240, 600 KB at 640 x 480. With the world's `lighting.renderer: "filament"`, the colour image comes from Filament; depth is unchanged. |
| `GetProperties` | Intrinsics of the color image, computed from `fov_deg` and the image size. The depth image has the same vertical field of view at its own size. |
| `GetPointCloud` | Colored binary PCD in meters, in the camera's frame. Pixels with nothing in view are left out. Works whether or not `depth` is set. |
