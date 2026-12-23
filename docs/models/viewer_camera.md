# Model viam-labs:mujoco-sim:viewer_camera

A view of the scene that a browser can move, for the simulation viewer app.
One client drives it with `DoCommand` and everyone else watches the same
`GetImages` stream. Configure one per machine.

It is separate from [`camera`](camera.md), so a viewer can never move a camera
the robot's code uses. Moving the view never rebuilds the scene or disturbs the
physics, and an unwatched viewer renders nothing.

## Configuration

```json
{
  "name": "viewer",
  "api": "rdk:component:camera",
  "model": "viam-labs:mujoco-sim:viewer_camera",
  "attributes": {
    "world": "sim-world",
    "position": [3, 3, 2],
    "target": [0, 0, 0.5]
  }
}
```

It has no `frame`: place it with `position` and `target`.

## Attributes

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `width` | int | No | `1280` | Image width in pixels: a multiple of 16 (viam-server's encoder crops the rest), at least 640. |
| `height` | int | No | `720` | Image height in pixels: even, at least 16. |
| `fov_deg` | float | No | `60` | Vertical field of view, between 0 and 180. |
| `position` | [x, y, z] | No | `[3, 3, 2]` | Where the camera starts, in meters, world axes, Z up. |
| `target` | [x, y, z] | No | `[0, 0, 0.5]` | What it looks at first. Must differ from `position`. |

A view, configured here or sent with `set_view`, needs `position` and `target`
at least 1 mm apart, and no coordinate beyond 1e6 m from the world's origin.

## Commands

Send each as `{"command": "<name>", ...}`. `client_id` is any non-empty string
that identifies one browser tab.

| Command | Does |
|---|---|
| `heartbeat {client_id}` | Send every 3 s. Keeps a joined client. It never registers anyone or grants control: an unknown client gets `joined: false`. |
| `join {client_id, watch_only}` | Registers a viewer. It drives only if nobody else is joined and `watch_only` is not set. A driver that joins again keeps control, unless `watch_only` is set: then it gives control up and stays joined, watching. |
| `take_control {client_id}` | A joined client starts driving, only if nobody is. |
| `leave {client_id}` | Best effort on tab close. |
| `set_view {client_id, seq, epoch, position, target}` | Driver only. Moves the camera. |
| `follow {client_id, body}` | Driver only. Follows a body from `list_followable`; `body: null` stops. The camera stays where it is. |
| `reset_view {client_id}` | Driver only. Back to the configured start, follow off. |
| `list_followable` | Returns `{"bodies": [...]}`: the bases, then the movable props. A base's origin is its chassis. |
| `get_timing {reset}` | Where a frame's time goes, since the last `reset`. |

Every command but the last two returns the same state:

```json
{"joined": true, "driving": true, "driver_present": true, "viewers": 1,
 "world": "sim-world", "session": "9f...", "seq": 12,
 "view": {"position": [3, 3, 2], "target": [0, 0, 0.5], "follow": null, "epoch": 1},
 "status": {"playing": true, "sim_time": 42.3, "real_time_factor": 0.98, "slips": 0, "warnings": {}}}
```

`world` and `status` are the world component's name and status. `session`
changes when the module restarts, which forgets every client.

`get_timing` returns:

| Key | Value |
|---|---|
| `stages` | `sim_wait` (until the view is captured: waiting for the sim thread), `wait` (from then until drawing starts: copying the sim's state and waiting for the render thread), `render` and `encode` (JPEG), each with `count`, `median_ms` and `p95_ms`. A `set_view` that arrives during `sim_wait` is still in that frame, so unlike the others it isn't time a move spends after being picked up. |
| `cpu_seconds` | CPU time used by `module` and `viam_server`; null where `ps` can't say. |
| `gl_renderer` | OpenGL's `GL_RENDERER`; `llvmpipe` means rendering in software. Null until the first frame. |
| `renderer` | `classic` or `filament`, whichever draws the frames. |

## Who drives

- One client drives at a time. A client that sends nothing for 10 s is dropped.
  If the driver goes while others watch, control stays free until one of them
  takes it.
- Control is a courtesy between the people watching, not access control: anyone
  who can reach the machine can call these commands with any `client_id`.
- The view, clients and `seq` survive a rebuild of the component.

## Coordinates, epoch and seq

With `follow` null, `position` and `target` are in the world. While following,
they are offsets from the body's origin along world axes, so the camera moves
with the body and the client sends nothing. The 1e6 m limit is on the world
coordinates (offset plus the body's origin), so following a body and stopping
never turns a legal view into one `set_view` refuses, unless the body itself
goes beyond the limit (a prop in endless free fall, say). `reset_view` recovers.

`epoch` goes up on every follow, unfollow, `reset_view`, loss of the followed
body and change of driver. A `set_view` with an old epoch changes nothing and
returns the current state. So does one whose `seq` isn't higher than the last
applied: a new driver continues from the returned `seq`.

Each image carries the `seq` it was rendered from in a strip of black and white
cells 16 pixels high along its bottom edge, which the app reads to measure the
delay from mouse to picture.

## Supported API

| Method | Notes |
|---|---|
| `GetImages` | One JPEG named `color`, with the strip. |
| `GetProperties` | Intrinsics computed from `fov_deg` and the image size, and `frame_rate` 30. |
| `GetPointCloud` | Not supported. |
| `DoCommand` | The commands above. |
