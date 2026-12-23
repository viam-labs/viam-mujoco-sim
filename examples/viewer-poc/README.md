# Browser viewer proof of concept

Does having the [viewer](../../docs/models/viewer_camera.md) open slow the
simulation, or a robot camera that shares its render thread? Two runs of
[mobile pick](../mobile-pick/README.md), one without a viewer open and one with,
answer that.

[`husky-viewer.json`](husky-viewer.json) is
[`husky-ur5e.json`](../mobile-pick/husky-ur5e.json) plus two cameras:

- `viewer`, a `viewer_camera` with its defaults (1280×720): the view the browser
  app shows.
- `robot-cam`, a 640×480 `camera` on the Husky, looking forward: the robot's own
  camera, which `measure.py` polls.

## Set up the machine

Copy the contents of `husky-viewer.json` into the machine's JSON configuration,
and replace `/ABSOLUTE/PATH/TO/viam-mujoco-sim/run.sh` with the path to your
checkout's `run.sh` (`make run.sh` creates it). If the machine already has a
`viam-labs:mujoco-sim` module, keep that entry instead of this one; it has to be
a build that includes `viewer_camera`.

Run every command below from the repository root. Take the address and an API
key from the machine's CONNECT tab. Fill them in for each of the two terminals.
`OUT` is where the JSON files go, and is created if missing:

```sh
ADDRESS="<machine address>"
KEY_ID="<api key id>"
KEY="<api key>"
OUT=results/local
```

## Run 1: no viewer open

Close every viewer tab, and any CONTROL tab showing a camera. In the first
terminal:

```sh
uv run python examples/viewer-poc/measure.py "$ADDRESS" "$KEY_ID" "$KEY" \
    --seconds 60 --label no-viewer --out "$OUT/no-viewer.json"
```

When it says `waiting for a world reset`, start the pick in the second:

```sh
uv run python examples/mobile-pick/mobile_pick.py "$ADDRESS" "$KEY_ID" "$KEY"
```

The reset at the start of the pick starts the 60 s.

## Run 2: a driver and two watchers

This run gives two things: `measure.py`'s file, as in run 1, and the delay
report that the simulation viewer app exports.

### 1. Open the viewer three times

Open the app's address fresh in three windows, and keep all three visible
(browsers slow down hidden tabs). Don't make a window by duplicating a tab:
duplicates share an identity, so the machine counts them as one viewer.

The first one opened drives. Check that it says "You're driving" and
"2 watching", and that the other two say "Watching". In the driver's window,
turn on Follow with the Husky selected.

### 2. Check the picture and the renderer

Do this before `measure.py` is started. The picture must show in all three
windows. Then, in the driver's window:

1. Type `check` in "Run label" and press "Start run".
2. Orbit for a few seconds, wait 5 seconds, and press "Export run".
3. Open the downloaded `check.json`. `gl_renderer` (from the camera's
   `get_timing`) must name a GPU. `llvmpipe` means rendering in software: stop,
   and fix that before measuring.

If the export is refused because frames can't be read, the video is arriving
downscaled. Fix that first too.

### 3. Start measure.py, then the pick

In the first terminal:

```sh
uv run python examples/viewer-poc/measure.py "$ADDRESS" "$KEY_ID" "$KEY" \
    --seconds 60 --label driver-and-two-watchers --out "$OUT/with-viewers.json"
```

When it says `waiting for a world reset: start mobile_pick.py now`, start the
pick, which resets the world, in the second:

```sh
uv run python examples/mobile-pick/mobile_pick.py "$ADDRESS" "$KEY_ID" "$KEY"
```

### 4. Press "Start run"

Wait until `measure.py` says `measuring for 60 s`. Then type `with-viewers-app`
in "Run label" in the driver's window and press "Start run". Never press it
before that: `measure.py` resets the camera's stage timings when it starts
measuring.

"Start run" resets them too, so the `timing` in `measure.py`'s file covers only
the shorter part of its run that follows. Take the stages from the app's export.

### 5. Orbit, then export

Drag in the driver's window to orbit, without stopping, for 60 s. Then press
"Export run" before touching anything else, and save the file in `$OUT`. If the
browser puts it in the downloads folder without asking, move it, from the
repository root:

```sh
mv ~/Downloads/with-viewers-app.json "$OUT/"
```

## Results

Each run of `measure.py` writes, and prints, one JSON file:

| Key | Value |
|---|---|
| `label`, `seconds` | From `--label`; the measured time. |
| `robot_cam` | `fps`: images completed per measured second, polled at up to 10 Hz with one request at a time (a reply that takes over 100 ms is followed at once by the next request), so 10 is the most. `latency_ms`: `median` and `p95` of the completed requests. `failed`: requests that returned no image. |
| `world_status` | `failed`: `status` requests that the machine answered with an error, so `real_time_factor_mean` has that many fewer readings. |
| `real_time_factor_mean` | Mean of the world's `real_time_factor`, read once a second. |
| `cpu_pct` | CPU time of `module` and `viam_server` as a percentage of one core, so it can pass 100. On Linux `ps` gives CPU time in whole seconds, so over 60 s each figure is only good to about 1.7 points. Null if the machine can't say. |
| `timing` | The viewer's [`get_timing`](../../docs/models/viewer_camera.md#commands) for this run, without `cpu_seconds` (totals since each process started; `cpu_pct` covers the run). |

Compare `real_time_factor_mean` and `robot_cam` between the two files. The delay
figures are in the app's export (`with-viewers-app.json`), which the app's README
describes.

A run is only saved if it was measured over one unbroken connection. `measure.py` writes no file
and exits non-zero, so run it again, if while it waits for the reset or measures:

- the connection drops, even if it comes back;
- a `status` request times out, or three image requests in a row do, or the last one does;
- the module restarts, as it also does when `viam-server` restarts (its `heartbeat` returns a new
  `session`);
- the last `heartbeat` fails, so a restart can't be ruled out;
- anything else it needs fails, such as the first `get_timing`. The message then names the type of
  error instead of saying the connection was lost.

A single image that times out, or an image or `status` request that the machine answers with an
error, doesn't end the run.

If only the last `get_timing` fails, and the `heartbeat` after it shows the same `session`, `timing`
and both `cpu_pct` values are null and the rest is still reported. The result is printed before the
file is written.

`--now` starts measuring at once instead of waiting for a reset.
