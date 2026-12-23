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

Open the simulation viewer app in three browser windows, all visible (browsers
slow down hidden tabs):

1. The first one opened drives. Check that it says "You're driving", and turn
   Follow on with the Husky selected.
2. The other two say "Watching".

Start `measure.py`:

```sh
uv run python examples/viewer-poc/measure.py "$ADDRESS" "$KEY_ID" "$KEY" \
    --seconds 60 --label driver-and-two-watchers --out "$OUT/with-viewers.json"
```

When it is waiting, start the pick as in run 1:

```sh
uv run python examples/mobile-pick/mobile_pick.py "$ADDRESS" "$KEY_ID" "$KEY"
```

Drag in the driver's window to orbit, without stopping, until `measure.py`
finishes.

## Results

Each run writes, and prints, one JSON file:

| Key | Value |
|---|---|
| `label`, `seconds` | From `--label`; the measured time. |
| `robot_cam` | `fps`: images completed per measured second, polled at up to 10 Hz with one request at a time (a reply that takes over 100 ms is followed at once by the next request), so 10 is the most. `latency_ms`: `median` and `p95` of the completed requests. `failed`: requests that returned no image. |
| `real_time_factor_mean` | Mean of the world's `real_time_factor`, read once a second. |
| `cpu_pct` | CPU time of `module` and `viam_server` as a percentage of one core, so it can pass 100. Null if the machine can't say. |
| `timing` | The viewer's [`get_timing`](../../docs/models/viewer_camera.md#commands) for this run, without `cpu_seconds` (totals since each process started; `cpu_pct` covers the run). |

Compare `real_time_factor_mean` and `robot_cam` between the two files.

If the last `get_timing` fails, `timing` and both `cpu_pct` values are null and the rest is still
reported. The result is printed before the file is written.

`--now` starts measuring at once instead of waiting for a reset.
