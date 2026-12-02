# Vision pick

[`examples/vision-pick/vision-pick.json`](vision-pick.json) is a UR5e with a
Robotiq 2F-85 and a wrist camera over a grey table of eight 40 mm tall
blocks, red and blue, 50 mm squares and 40 x 80 mm rectangles at assorted
turns, 130 mm apart (the planner clears a neighbour with the 2F-85's served
shape; a 150 mm box round the gripper would not), and a
red, a blue and a "clear" bin at the table's ends, out of the camera's view.
The table top sits 5 mm over the sim's floor plane (flush, the two
z-fight). It configures two perception pipelines on the wrist camera,
from the registry, and a grasp tracker over each:

- `shapes`, [`devrel:shape-finder:detector`](https://app.viam.com/module/devrel/shape-finder):
  coloured squares and rectangles in the image, labelled `<shape>-<colour>`;
  and `shape-segments`, [`viam:vision:detections-to-segments`](https://app.viam.com/module/viam/detections-to-segments)
  over it: each detection's points from the camera's point cloud.
- `objects`, [`viam:obstacles-pointcloud:obstacles-pointcloud`](https://app.viam.com/module/viam/obstacles-pointcloud):
  the point cloud's clusters above the table, unlabelled. Its
  `max_dist_from_plane_mm` is 10: at the default 100 mm the 40 mm blocks
  would count as table.

[`examples/vision-pick/vision_pick.py`](vision_pick.py) picks every block it
finds:

```sh
uv run python examples/vision-pick/vision_pick.py <machine address> <api key id> <api key> [--vision shapes|pointcloud]
```

The grasps come from the [`viam-labs:grasp-pose`](https://github.com/viam-labs/grasp-pose)
module: a `top-down` pose tracker per pipeline, `shape-grasps` over
`shape-segments` and `object-grasps` over `objects`:

```json
{
  "name": "shape-grasps",
  "api": "rdk:component:pose_tracker",
  "model": "viam-labs:grasp-pose:top-down",
  "attributes": {
    "vision": "shape-segments",
    "camera": "wrist-cam",
    "support_z_mm": 5,
    "gripper": {"type": "parallel", "max_opening_mm": 85, "finger_depth_mm": 40, "finger_width_mm": 22, "finger_thickness_mm": 8, "opening_axis": "x"}
  }
}
```

Each round the camera surveys the table from 450 mm straight above (every
survey moves the arm to fixed joints, `SURVEY_JOINTS_DEG`, that put the camera
over the blocks with the arm out of its view) and the
script calls the tracker's `grasps` DoCommand. It returns each object's
fitted box (centre, yaw, size, label) and its ranked grasp poses, all in the
world frame. See the [module's README](https://github.com/viam-labs/grasp-pose#readme)
for how grasps are found; it needs vision services that serve GetDetections3D
(detections-to-segments 1.4.0 or obstacles-pointcloud 0.2.0 or later). The
script tries the best grasp of the nearest object that has grasps, then that
object's next grasp, then the next object; while it picks one block, the
other objects' boxes go to the motion planner as obstacles, so the gripper
clears the neighbours as they were seen. With `shapes` a block goes in the
bin of its label's colour (only the colour: shape-finder sizes its boxes
upright, so a turned rectangle can read as a square); with `pointcloud`,
which has no labels, every block goes in the clear bin. After each survey
the script scores the objects against the blocks' true poses (the world's
`get_prop_pose`), and at the end reports where every block landed.

The suction cell, [`examples/vision-pick/vision-pick-suction.json`](vision-pick-suction.json),
swaps the 2F-85 for a Robotiq ePick and configures the trackers with
`"gripper": {"type": "suction", "cup_diameter_mm": 45}`. It runs the same
script, `--vision shapes|pointcloud`.

On a MacBook (viam-server v1.16.0; shape-finder 0.1.0, detections-to-segments
1.4.0, obstacles-pointcloud 0.2.0, grasp-pose 0.1.0):

| Cell | `--vision` | Seen on the first survey | Missed | Spurious | Detection error (median) | In the right bin | Time |
|---|---|---|---|---|---|---|---|
| 2F-85 | `shapes` | 8 / 8 | 0 | 0 | 1.1 mm, 0.0 deg | 8 / 8 | 142 s |
| 2F-85 | `pointcloud` | 8 / 8 | 0 | 0 | 0.8 mm, 0.0 deg | 8 / 8 | 123 s |
| ePick | `shapes` | 8 / 8 | 0 | 0 | 0.8 mm, 0.0 deg | 8 / 8 | 125 s |
| ePick | `pointcloud` | 8 / 8 | 0 | 0 | 0.9 mm, 0.0 deg | 8 / 8 | 123 s |

Missed counts the blocks a later survey didn't see (each was seen again on
the next); runs vary by a few misses and seconds.

The sim's camera has no noise, so both pipelines find the blocks to under a
millimetre; the difference is what they tell you. Only shapes says which bin
a block belongs in, and only obstacles-pointcloud strips the table from what
it returns.
