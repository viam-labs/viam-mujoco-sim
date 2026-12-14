# ALOHA bimanual handover for ACT

A loop for training and running a bimanual policy on Viam. A scripted expert records ALOHA handover demos
(the left arm lifts a bar off the table, hands it to the right arm mid-air, the right arm sets it down on the
target) with capture control, one dataset trains an ACT `joints` checkpoint and an ACT `ee` checkpoint, and each
is scored on held-out seeds through `vla:controller`. The bar to clear is 15 of 30.

| File | What it is |
|---|---|
| `aloha-bimanual-act.json` | The cell: the ALOHA, a scene camera, a wrist camera per arm, a bar, `capture-control` |
| `handover.py` | The geometry, the expert's timeline, and the success check, shared by the scripts |
| `expert.py` | Streams both arms through the motion service's teleop, one episode per seed, with capture |
| `eval.py` | Runs a `vla:controller` on the held-out seeds and scores it |
| `episodes.jsonl`, `ceiling.jsonl`, `eval-<controller>.jsonl` | Written by the scripts: `{seed, success, duration_s, planned_s}` per expert episode, the same for the expert's ceiling run, and `{seed, success, seconds, error, handed, bar_mm, off_target_mm, holding}` per eval episode (`handed`: the right gripper held the bar at some point, which success requires) |

Notes on the cell:

- The bar is 240 x 30 x 30 mm and weighs 0.0002 kg. That is a workaround: props have no torsional friction in the
  module, so a heavier bar twists out of the jaws. Treat the mass as a sim detail, not a measurement.
- The handoff is in mid-air, with no pedestal. Each gripper holds one end of the bar, 90 mm from its center.
- Each wrist camera sits to one side of its jaws, tilted 40 degrees, 80 degree field of view, with both jaw tips in view.
- `TIME_LIMIT_S` (43 s) is `eval.py`'s per-episode limit: 1.5x the expert's run, rounded up.

## Runbook

Start `viam-server` with the cell config only while a stage needs it, and stop it after. Run scripts from the
repo root.

| Stage | Action |
|---|---|
| Cell | Create a machine from `aloha-bimanual-act.json` (replace the module path placeholder) |
| Demos | `uv run python examples/aloha-bimanual-act/expert.py <address> <key-id> <key> --seeds 0-149` (one sequence per episode, tagged `seed:<n>` and `cmd:<task>`) |
| Curate | Build a dataset (for example `aloha-handover-v1`) from the sequences whose `seed:` tag succeeded in `episodes.jsonl` (a rerun seed appends a row and a sequence: go by its latest row and drop the older sequence) |
| Train | The two jobs below |
| Deploy | Each model as a `vla:policy` service plus a `vla:controller` (configs below); run one controller at a time |
| Ceiling | `uv run python examples/aloha-bimanual-act/expert.py <address> <key-id> <key> --no-capture --seeds 1000-1029` |
| Evaluate | `uv run python examples/aloha-bimanual-act/eval.py <address> <key-id> <key> --controller aloha-act-joints` (then `aloha-act-ee`); compare to 15/30 and to the ceiling |
| Iterate | Below the bar: train longer first (see below); then record expert demos on new training seeds (150 and up, never the eval seeds 1000-1029; `expert.py` refuses them), build dataset v2, retrain |

## Training

Both jobs use the same dataset. At 20000 steps (about 4.5 epochs on the 139 demos that succeeded) the policies only partly follow the
bar and scored 11/30 and 12/30; at 100000 steps they scored 14-17/30 over two runs (joints) and 28/30 (ee).
Those runs started the controller the moment the reset finished, while the demos only start recording once the expert has planned.
`eval.py` now waits 0.5 s first, as the demos do: joints then scored 24/30 in one run.
Repeat runs on the same seeds differ by a few episodes. The mujoco-sim gripper reads 100 open, 0 closed, so the controller's `open_value`
and `closed_value` must match `gripper_open` and `gripper_closed`.

The script needs a `lerobot-training` version with `--arms` (0.3.0 or later).

`aloha-handover-joints` (14 dims):

```sh
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=aloha-handover-joints --model-version=1 --script-name=viam-labs:lerobot-training \
  --version=<version> --container-id=<container-id> \
  --args=arms="'left-arm right-arm'",grippers="'left-gripper right-gripper'",gripper_open=100,gripper_closed=0,cameras="'scene-cam left-wrist-cam right-wrist-cam'",image_size=224,policy=act,steps=100000,action_space=joints
```

`aloha-handover-ee` (20 dims):

```sh
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=aloha-handover-ee --model-version=1 --script-name=viam-labs:lerobot-training \
  --version=<version> --container-id=<container-id> \
  --args=arms="'left-arm right-arm'",grippers="'left-gripper right-gripper'",gripper_open=100,gripper_closed=0,cameras="'scene-cam left-wrist-cam right-wrist-cam'",image_size=224,policy=act,steps=100000,action_space=ee
```

## Policy and controller configs

Each controller's `policy_service` is a `vla:policy` that loads a trained model package, for example:

```json
{"name": "aloha-policy-ee", "api": "rdk:service:generic", "model": "viam-labs:vla:policy",
 "attributes": {"model_path": "${packages.ml_model.aloha-handover-ee}"}}
```

with the package `{"name": "aloha-handover-ee", "package": "<org-id>/aloha-handover-ee", "type": "ml_model", "version": "<n>"}`
and the `viam-labs:vla` module. `aloha-policy-joints` is the same with the joints model.

The joints controller streams each arm's targets (`arm_write: "stream"`): `MoveToJointPositions` waits for the
arm to settle, which would eat the 100 ms tick.

An `ee` checkpoint is in each arm's base frame, so each limb's `reference_frame` is `<arm>_origin`.
The demos open with a fast tool-down swing that teleop trails by more than the default lead limit, so the `ee`
controller raises `safety.max_lead_mm` to 250. Set the `vla` module's `log_level` to `error`: its log traffic
over the module connection can drop the controller's RPCs mid-run.

```json
{"name": "aloha-act-joints", "api": "rdk:service:generic", "model": "viam-labs:vla:controller",
 "attributes": {"policy_service": "aloha-policy-joints", "action_space": "joints", "arm_write": "stream",
   "cameras": ["scene-cam", "left-wrist-cam", "right-wrist-cam"], "fps": 10,
   "limbs": [
     {"name": "left", "arm": "left-arm", "gripper": {"type": "do_command", "name": "left-gripper", "open_value": 100, "closed_value": 0}},
     {"name": "right", "arm": "right-arm", "gripper": {"type": "do_command", "name": "right-gripper", "open_value": 100, "closed_value": 0}}]}}
```

```json
{"name": "aloha-act-ee", "api": "rdk:service:generic", "model": "viam-labs:vla:controller",
 "attributes": {"policy_service": "aloha-policy-ee", "action_space": "ee-pose", "motion": "builtin",
   "cameras": ["scene-cam", "left-wrist-cam", "right-wrist-cam"], "fps": 10,
   "safety": {"max_lead_mm": 250},
   "limbs": [
     {"name": "left", "arm": "left-arm", "frame": "left-gripper", "reference_frame": "left-arm_origin",
      "gripper": {"type": "do_command", "name": "left-gripper", "open_value": 100, "closed_value": 0}},
     {"name": "right", "arm": "right-arm", "frame": "right-gripper", "reference_frame": "right-arm_origin",
      "gripper": {"type": "do_command", "name": "right-gripper", "open_value": 100, "closed_value": 0}}]}}
```
