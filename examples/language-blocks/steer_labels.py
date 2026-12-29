"""One labels package for lerobot-training from both sets of demos: expert.py's and steer_expert.py's.

Usage: uv run python examples/language-blocks/steer_labels.py <episodes.jsonl> <steer-episodes.jsonl> <out-dir>

Writes sequence_annotations.parquet, task_paraphrases.parquet, command_tasks.json (the placeholder task of the
demos that have no full task) and episodes.txt, the tags of the successful episodes: the sequences to put in the
training dataset. Needs the dev dependencies (pyarrow)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b
import steer
import wordings
from package_labels import SOURCE, SPANS

# wordings.TRAIN, naming each block's bin: (the first clause, each later one)
SORT_TRAIN = (
    ("place the {colour} block in the {bin} bin", ", then place the {colour} one in the {bin} bin"),
    ("move the {colour} block into the {bin} bin", ", followed by the {colour} block into the {bin} bin"),
    ("drop the {colour} cube in the {bin} bin", ", then the {colour} cube in the {bin} bin"),
    ("pick up the {colour} block and put it in the {bin} bin",
     ", then do the same with the {colour} one, into the {bin} bin"),
    ("the {colour} block goes in the {bin} bin", ", and after that the {colour} one goes in the {bin} bin"),
    ("sort the {colour} block into the {bin} bin", ", next the {colour} block into the {bin} bin"),
    ("please put the {colour} cube into the {bin} bin", " and then the {colour} cube into the {bin} bin"),
    ("take the {colour} block to the {bin} bin", ", after it the {colour} block to the {bin} bin"),
    ("into the {bin} bin with the {colour} block", ", then into the {bin} bin with the {colour} block"),
    ("I want the {colour} block in the {bin} bin", ", then the {colour} one in the {bin} bin"),
)
_CLAUSE = re.compile(rf"put the (?P<colour>{'|'.join(b.COLOURS)}) block in the (?P<bin>{'|'.join(steer.BINS)}) bin")


def sort_wordings(task: str) -> list[str]:
    """Ten other ways to say a sort sentence."""
    clauses = [_CLAUSE.fullmatch(c) for c in task.split(", then ")]
    if not all(clauses):
        raise SystemExit(f"not a sort sentence: {task!r}")
    first, *rest = [c.groupdict() for c in clauses]
    return [head.format(**first) + "".join(link.format(**c) for c in rest) for head, link in SORT_TRAIN]


REHEARSALS = {seed for _, rehearsal in steer.SEEDS.values() for seed in rehearsal}


def _rows(path: Path) -> list[dict]:
    """b.read_rows, naming the line a killed run or an edit left unreadable."""
    rows = []
    for n, line in enumerate(path.read_text().splitlines() if path.exists() else [], 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise SystemExit(f"{path}: line {n} is not JSON") from None
    return rows


def _kept(path: Path) -> list[dict]:
    """Each seed's latest successful episode, rehearsals aside."""
    kept = [r for seed, r in sorted(b.latest_successes(_rows(path)).items()) if seed not in REHEARSALS]
    if not kept:
        raise SystemExit(f"{path}: no successful episodes")
    unnamed = [r["seed"] for r in kept if not r["episode"]]
    if unnamed:
        raise SystemExit(f"{path}: seed {unnamed[0]} has no episode tag (was it recorded?)")
    return kept


def package(episodes: Path, steer_episodes: Path, out_dir: Path) -> None:
    old, new = _kept(episodes), _kept(steer_episodes)
    held = [r["seed"] for r in old if tuple(r["order"]) in b.HELD_OUT]
    if held:
        raise SystemExit(f"{episodes}: seed(s) {held} demonstrate a held-out order")
    twice = sorted(tag for tag, n in Counter(r["episode"] for r in old + new).items() if n > 1)
    if twice:
        raise SystemExit(f"{episodes}, {steer_episodes}: more than one row has {', '.join(twice)}")
    said = {b.task_text(o): wordings.train_wordings(o) for o in b.TRAIN_ORDERS}
    for r in new:
        if r["task"] != steer.COMMAND_TASK:
            try:
                said[r["task"]] = sort_wordings(r["task"])
            except SystemExit as e:
                raise SystemExit(f"{steer_episodes}: {r['episode']}: {e}") from None
    spans = [{"episode": r["episode"], "kind": s["kind"], "text": s["text"], "start_time": round(s["start"] * 1e6),
              "end_time": round(s["end"] * 1e6), "camera": None, "source": SOURCE}
             for r in old + new for s in r["spans"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(spans, schema=SPANS), out_dir / "sequence_annotations.parquet")
    pq.write_table(pa.Table.from_pylist([{"task": task, "text": t} for task, texts in said.items() for t in texts],
                                        schema=pa.schema([("task", pa.string()), ("text", pa.string())])),
                   out_dir / "task_paraphrases.parquet")
    (out_dir / "command_tasks.json").write_text(json.dumps([steer.COMMAND_TASK]) + "\n")
    (out_dir / "episodes.txt").write_text("".join(f"{r['episode']}\n" for r in old + new))
    print(f"{out_dir}: {len(old)} + {len(new)} episodes, {len(spans)} spans")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episodes", type=Path)
    p.add_argument("steer_episodes", type=Path)
    p.add_argument("out_dir", type=Path)
    a = p.parse_args()
    package(a.episodes, a.steer_episodes, a.out_dir)


if __name__ == "__main__":
    main()
