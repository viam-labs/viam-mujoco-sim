# ALOHA handover

[`aloha-handover.json`](aloha-handover.json) is the bundled ALOHA bimanual cell: two arms from one robot file
on a table. [`aloha_handover.py`](aloha_handover.py) has the left arm pick up a block and set it down in the
middle, and the right arm carry it on.

```sh
uv run python examples/aloha-handover/aloha_handover.py <machine address> <api key id> <api key>
```

The robot model, and how its limbs are configured, is in [robot](../../docs/models/robot.md).
