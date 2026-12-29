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
| `steer` | the 3 single blocks | another block is named at `start`, then `set_instruction` sends `pick up the <colour> block` (see [Steering](#steering)) |
| `steps` | the 11 training orders | one block at a time: the first at `start`, then `set_instruction` sends each next one (see [One step at a time](#one-step-at-a-time)) |

An eval run ends at success, at the first mistake, or after **30 s per block** (30, 60 or 90 s), counted from the
controller reporting `running` (about twice what the expert takes). Except under `steer`, success is the order's
blocks in the bin, a mistake is a block binned out of order, and a block counts only once the gripper has let go of
it.

### Steering

The run starts with `put the <first> block in the bin`. When the tool's horizontal distance to that block's starting
place falls below half what it was at home, and before anything has been grasped, `set_instruction` sends
`pick up the <other> block`, the subtask the policies train on. Success is the new block being the first one lifted;
lifting another first is a mistake. The run ends at that lift, and what is in the bin does not matter. A run that
reaches the limit without ever getting halfway is a failure with `ended` `timeout_unsteered`.

### One step at a time

`steps` measures whether a policy does better on two and three blocks when it is given one at a time, with a
perfect planner: the script uses the simulator's true block positions, so this is a best case. The run starts with
`put the <first> block in the bin`; each time that block counts as binned, `set_instruction` sends the same sentence
for the next. Order, layout, scoring and time limit are those of `seen` with the same seed and `--blocks`. The
controller does not drop what it has already planned for the old sentence, which still plays out. No demo shows a
single-block sentence with other blocks already in the bin, so every step after the first is a new situation for the
policy. The row's `commands` gives each sentence sent, when (seconds since `running`), and `since_landed_s`, the
time since the block before it was first seen in the bin and let go. It can't be run with `--self-driven`: the
first `set_instruction` would stop the policy writing its own subtasks.

`report.py` pairs `steps`, `seen` and `wording` of one run by seed and order (McNemar), so give it their files
together and use the same `--blocks` or none. It also shows success at each position in the order, wrong-block
picks and the medians of `empty_closed_s` and of the run's seconds.

`seen`, `wording`, `held_out` and `steps` rows also hold `picks`, every lift as colour, seconds and `wanted` (the
colour that was next to go in), and
`empty_closed_s`, the time the gripper was under 90% open and holding nothing (empty, a full close reads about 2%),
sampled at the poll rate.

### How a run ends

| `ended` | |
|---|---|
| `success`, `mistake`, `timeout` | as above |
| `timeout_unsteered` | `steer` only: the limit came before the instruction could be sent |
| `no_subtask` | self-driven: the policy's first subtask was empty. A failure |
| `controller_error` | the controller stopped with an error once running. A failure; `report.py` counts these, so look for an infrastructure fault before blaming the policy |
| `bounced_out` | the order was met when the run ended, but not after the rest that follows the stop. A failure |
| `wrong_block_unsteered` | `steer` only: a block other than the named one was lifted before the instruction could be sent. A failure |
| `error` | the run says nothing about the policy (an RPC failed, the controller never got going, the named block was lifted before the steering instruction could be sent). Not scored; run the command again |

## Demonstrations

Recorded episodes vary how the arm reaches each block (`plan(..., varied=True)`): most start away from home, the
descent can start as low as 100 mm, and half the approaches are bumped off course and recover. π0.5 trained on
308 demos without this (every approach a straight line from home, low only over a block) scored 0/10 live, and
parked 80 mm beside a block it went straight down, correcting about 10% of the offset. The ceiling and probe runs
use the unvaried plan. Each recorded row has `"varied": true` and, in `bumps`, the start and end time of each push.
`expert.py` will not record into an `episodes.jsonl` with successful demos from before the variation: move that
file away first.

## Runbook

The scripts take `<address> <key-id> <key>`, or read `VIAM_ADDRESS`, `VIAM_API_KEY_ID` and `VIAM_API_KEY`; they
write neither to a file. Run them from the repo root. **Run `expert.py` on the machine that runs `viam-server`**:
label times come from its clock and frame times from viam-server's.

Run long jobs inside `tmux` or with `nohup`, so a dropped SSH session doesn't end them. On SIGTERM or SIGHUP
`expert.py` stops capture and teleop and `eval.py` stops the controller, then they exit; `kill -9` skips that, and
the next `expert.py` run stops capture at startup. `expert.py` skips a seed whose run fails (run the command again
for it) and `eval.py` marks it `error`; both stop after three failed seeds in a row.

| Stage | Command or action |
|---|---|
| Cell | A machine from `language-blocks.json` (replace the module path) |
| Expert check | `uv run python examples/language-blocks/expert.py --seeds 0-4 --no-capture` |
| Trial | `uv run python examples/language-blocks/expert.py --seeds 0-9 --per-order 28`, then look at the frames and where the labels change. The next step keeps these episodes |
| Demos | `uv run python examples/language-blocks/expert.py --seeds 0-599 --per-order 28` (308 episodes). A rerun skips recorded seeds |
| Labels | `uv run python examples/language-blocks/package_labels.py examples/language-blocks/episodes.jsonl examples/language-blocks/labels` |
| Dataset | [A sequence dataset from `labels/episodes.txt`](#dataset) |
| Upload labels | `tar -czf language-labels.tar.gz -C examples/language-blocks/labels .`, then `viam packages upload --org-id=<org-id> --name=language-blocks-labels --version=1 --type=ml_model --model-framework=unspecified --model-type=unspecified --path=language-labels.tar.gz` |
| Ceiling | `expert.py --seeds 10000-10049 --no-capture`, and again with `--condition held_out` |
| Baseline check | `eval.py --controller language-pi05 --condition seen --blocks 1 --seeds 6000-6019`: go on at 10 of 20 |
| Evaluate | For each controller: `eval.py --controller <name> --condition seen`, then `wording`, then `held_out`; add `--self-driven` for FineART-VLA. To try one block at a time, `--condition steps`, never `--self-driven` |
| Steering | `eval.py --controller language-fineart --condition steer --self-driven` |
| Subtask probe | `expert.py --seeds 5000-5021 --probe language-fineart-policy`: the share over `probe.jsonl`, successful expert episodes only, an empty subtask counting as a miss. A probed seed is not repeated |
| Report | `uv run python examples/language-blocks/report.py examples/language-blocks/{eval-*,ceiling}.jsonl` |

Run one controller at a time. `eval.py` skips seeds already in its file unless they errored, so move
`eval-<controller>-*.jsonl` away before measuring a retrained model. `report.py` counts seeds 10000-10049; pass
`--seeds 6000-6019` for the baseline check. Its `errors` column counts every attempt that ended in `error`, those
a rerun has since replaced included.

Each `vla:policy` loads its model as soon as it is configured, and the machine has one 24 GB L4: keep only the
policy under test, and its controller, in the config.

The report also gives each policy's `sequential regime` and `starved ticks per run`, from the controller's
`status`. A self-driven policy shares its GPU between subtasks and actions, which can push the controller into
`sequential`, where the arm pauses between chunks: that costs it time against the 30 s per block that the other
policies don't pay. If it shows up, first make `infer` faster (fewer `num_steps`, an attribute of the
`vla:policy`): a longer `subtask_interval_s` may not prevent the switch. Change `num_steps` on every policy compared,
or report the difference. `unknown` means the value was not recorded, not that it was zero.

### Dataset

The training dataset holds the sequences tagged with the episodes in `labels/episodes.txt`, and no others. Create
it, then add them by tag. Wait until the data manager has finished syncing the captures before building the
dataset. This takes an API key for the organization, not the machine's:

```sh
viam dataset create --org-id=<org-id> --name=language-blocks --type=sequence   # prints the dataset's id

export VIAM_ORG_ID=<org-id> DATASET_ID=<dataset-id>
read -rp 'API key ID: ' VIAM_ORG_API_KEY_ID && read -rsp 'API key: ' VIAM_ORG_API_KEY   # not in shell history
export VIAM_ORG_API_KEY_ID VIAM_ORG_API_KEY

uv run python - <<'EOF'
import asyncio, os, sys
from pathlib import Path
from viam.app.viam_client import ViamClient
from viam.rpc.dial import DialOptions


async def main():
    wanted = set(Path("examples/language-blocks/labels/episodes.txt").read_text().split())
    app = await ViamClient.create_from_dial_options(DialOptions.with_api_key(key, key_id))
    found, token = {}, None
    while True:
        page, token = await app.data_client.list_sequences(os.environ["VIAM_ORG_ID"], page_token=token, page_size=100)
        found |= {tag: s.id for s in page for tag in s.sequence_tags if tag in wanted}
        if not token:
            break
    if wanted - set(found):
        raise SystemExit(f"not found (still syncing?): {sorted(wanted - set(found))}")
    await app.data_client.add_sequences_to_dataset(os.environ["DATASET_ID"], list(found.values()))
    print(f"added {len(found)} sequences")
    app.close()


key_id, key = os.environ["VIAM_ORG_API_KEY_ID"], os.environ["VIAM_ORG_API_KEY"]
try:
    asyncio.run(main())
except Exception as e:  # a traceback or message can carry the key
    sys.exit(f"{type(e).__name__}: {e}".replace(key, "<redacted>").replace(key_id, "<redacted>"))
EOF
```

Submit a job with `--labels` on a new dataset first. It stops at a sequence that has no labels, such as a failed
episode; a job without `--labels` would train on it without a word.

## Training

Shared arguments for every job:

```
arms=pick-arm,grippers=pick-gripper,gripper_open=100,gripper_closed=0,cameras="'scene-cam wrist-cam'",image_size=224,fps=10,action_space=joints
```

Give both the same `batch_size`, `steps` and GPUs.

| Model | Extra arguments |
|---|---|
| `language-pi05` | `policy=pi05,batch_size=16,steps=10000` |
| `language-pi05-para` | `policy=pi05,batch_size=16,steps=10000,labels=viam:<org-id>/language-blocks-labels@1,label_mode=language` |

```sh
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=<model> --model-version=1 --script-name=<script> --version=<version> --container-id=<container-id> \
  --args=<shared>,<extra>
```

`--labels` needs a `lerobot-training` version that has it.

`language-fineart`, in the commands above and the configs below, stands for a FineART-VLA model, which writes its own
subtasks. `lerobot-training` has no preset for it: ours, a LoRA fine-tune on these demos, named the subtask right on
98% of frames but finished 1 of 122 two- and three-block runs, where `language-pi05` finished 79. For a π0.5 model,
use the same configs with its name, and leave out `--self-driven`.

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
   "arm_write": "stream", "fps": 10, "stream_lead_s": 0.2,
   "cameras": {"observation.images.scene_cam": "scene-cam", "observation.images.wrist_cam": "wrist-cam"},
   "state_joint_indices": [0, 1, 2, 3, 4, 5],
   "gripper": {"type": "do_command", "name": "pick-gripper", "open_value": 100, "closed_value": 0,
               "write_args": {"squeeze": 10}}}}
```

`squeeze` closes the gripper 10 points further than a command below 90 asks, and every policy needs it, the same
value: the trained action is the next measured opening, so "closed" on a block is the 55 the block leaves the jaws
at, and sent back as it is the block slips out. With squeeze 10, commands from about 56 to 66 no longer release a
held block. Keep `open_value` and `closed_value`: they also scale the state.

`stream_lead_s`: measured, the simulated arm reaches a streamed point 0.2 s after it is due, and without the lead
the arm runs behind the plan and the gripper closes early. Use the same value for every policy.

`language-pi05` and `language-pi05-para` are the same with their own names, policies and models.
