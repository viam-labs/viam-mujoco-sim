# Language-conditioned block sorting

A UR5e with a 2F-85 puts red, green and blue blocks in a bin in the order a sentence gives ("put the red block
in the bin, then the blue block"). A scripted expert records demonstrations with timed subtask and motion labels,
and `eval.py` compares policies on them: π0.5 on the task alone, π0.5 with task paraphrases, and FineART-VLA
writing its own subtasks.

| File | What it is |
|---|---|
| `language-blocks.json` | The cell: the arm and gripper, a scene camera, a wrist camera, three blocks, the bin, `capture-control` |
| `blocks.py`, `wordings.py` | Orders, layouts, the expert's plan and labels, scoring; ten training and five held-out wordings per order |
| `expert.py` | Records demonstrations, measures the expert's ceiling, probes a policy's subtasks |
| `package_labels.py` | Makes the labels package from `episodes.jsonl` |
| `eval.py`, `report.py` | Run a `vla:controller` under one condition; tabulate results |

## Tasks, seeds and conditions

Fifteen orders of one, two or three blocks. Four are never demonstrated: blue-red, green-blue, green-red-blue and
blue-green-red. A seed fixes the layout and, with `--blocks` and the condition, the order; over a run of
consecutive seeds the orders' counts differ by at most one.

| Seeds | Use |
|---|---|
| 0-599 | demonstrations |
| 5000-5021 | subtask probe |
| 6000-6019 | π0.5 single-block baseline check |
| 10000-10049 | evaluation |

| `--condition` | Orders | Instruction |
|---|---|---|
| `seen` | the 11 training orders | canonical |
| `wording` | the 11 training orders | a held-out wording |
| `held_out` | the 4 held-out orders | canonical |
| `steer` | the 3 single blocks | another block is named at `start`; once the tool has moved 20 mm, `set_instruction` names the scored one |

An eval run ends at success, at the first block binned out of order, or after **30 s per block** (30, 60 or 90 s),
counted from the controller reporting `running` (about twice what the expert takes). A block counts only once the
gripper has let go of it.

## Runbook

The scripts take `<address> <key-id> <key>`, or read `VIAM_ADDRESS`, `VIAM_API_KEY_ID` and `VIAM_API_KEY`; they
write neither to a file. Run them from the repo root. **Run `expert.py` on the machine that runs `viam-server`**:
label times come from its clock and frame times from viam-server's.

| Stage | Command or action |
|---|---|
| Cell | A machine from `language-blocks.json` (replace the module path) |
| Expert check | `uv run python examples/language-blocks/expert.py --seeds 0-4 --no-capture` |
| Demos | `uv run python examples/language-blocks/expert.py --seeds 0-599 --per-order 28` (308 episodes). A rerun skips recorded seeds |
| Labels | `uv run python examples/language-blocks/package_labels.py examples/language-blocks/episodes.jsonl examples/language-blocks/labels` |
| Dataset | A sequence dataset of exactly the sequences whose `episode:` tag is in `labels/episodes.txt` |
| Upload labels | `tar -czf language-labels.tar.gz -C examples/language-blocks/labels .`, then `viam packages upload --org-id=<org-id> --name=language-blocks-labels --version=1 --type=ml_model --path=language-labels.tar.gz` |
| Ceiling | `expert.py --seeds 10000-10049 --no-capture`, and again with `--condition held_out` |
| Baseline check | `eval.py --controller language-pi05 --condition seen --blocks 1 --seeds 6000-6019`: go on at 10 of 20 |
| Evaluate | For each controller: `eval.py --controller <name> --condition seen`, then `wording`, then `held_out`; add `--self-driven` for FineART-VLA |
| Steering | `eval.py --controller language-fineart --condition steer --self-driven` |
| Subtask probe | `expert.py --seeds 5000-5021 --probe language-fineart-policy` |
| Report | `uv run python examples/language-blocks/report.py examples/language-blocks/{eval-*,ceiling}.jsonl` |

Run one controller at a time. `eval.py` skips seeds already in its file unless they errored, so move
`eval-<controller>-*.jsonl` away before measuring a retrained model. An `error` row is a run that says nothing
about the policy (an RPC failed, the controller never got going); run the command again to redo those. A
controller that fails once it is running is the policy's result and is kept. `report.py` counts seeds 10000-10049;
pass `--seeds 6000-6019` for the baseline check.

## Training

Shared arguments for every job:

```
arms=pick-arm,grippers=pick-gripper,gripper_open=100,gripper_closed=0,cameras="'scene-cam wrist-cam'",image_size=224,fps=10,action_space=joints
```

Give the three the same number of epochs, about 10: `steps` = 10 x frames / (`batch_size` x GPUs).

| Model | Extra arguments |
|---|---|
| `language-pi05` | `policy=pi05,batch_size=16,steps=<steps>` |
| `language-pi05-para` | `policy=pi05,batch_size=16,steps=<steps>,labels=viam:<org-id>/language-blocks-labels@1,label_mode=language` |
| `language-fineart` | `policy=fineart_vla,batch_size=<n>,steps=<steps>,labels=viam:<org-id>/language-blocks-labels@1,label_mode=language` |

```sh
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=<model> --model-version=1 --script-name=<script> --version=<version> --container-id=<container-id> \
  --args=<shared>,<extra>
```

`--labels` needs a `lerobot-training` version that has it.

## Policy and controller configs

Each model needs a `vla:policy` and a `vla:controller`, from a `viam-labs:vla` module that has `next_subtask` and
self-driven runs. The policy, with the package `{"name": "<model>", "package": "<org-id>/<model>", "type":
"ml_model", "version": "<n>"}`:

```json
{"name": "language-fineart-policy", "api": "rdk:service:generic", "model": "viam-labs:vla:policy",
 "attributes": {"model_path": "${packages.ml_model.language-fineart}", "dtype": "bfloat16"}}
```

The controller, with cameras in training order:

```json
{"name": "language-fineart", "api": "rdk:service:generic", "model": "viam-labs:vla:controller",
 "attributes": {"policy_service": "language-fineart-policy", "arm": "pick-arm", "action_space": "joints",
   "arm_write": "stream", "fps": 10,
   "cameras": {"observation.images.scene_cam": "scene-cam", "observation.images.wrist_cam": "wrist-cam"},
   "state_joint_indices": [0, 1, 2, 3, 4, 5],
   "gripper": {"type": "do_command", "name": "pick-gripper", "open_value": 100, "closed_value": 0}}}
```

`language-pi05` and `language-pi05-para` are the same with their own names, policies and models.
