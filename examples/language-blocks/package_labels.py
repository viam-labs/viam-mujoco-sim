"""Turn expert.py's episodes.jsonl into the labels package lerobot-training takes with --labels.

Usage: uv run python examples/language-blocks/package_labels.py examples/language-blocks/episodes.jsonl <out-dir>

Writes sequence_annotations.parquet, task_paraphrases.parquet and episodes.txt, the tags of the successful
episodes: the sequences to put in the training dataset. Needs the dev dependencies (pyarrow)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b
import wordings

SOURCE = "script"  # the simulator's scripted expert
STAMP = pa.timestamp("us", tz="UTC")
SPANS = pa.schema([("episode", pa.string()), ("kind", pa.string()), ("text", pa.string()), ("start_time", STAMP),
                   ("end_time", STAMP), ("camera", pa.string()), ("source", pa.string())])


def package(episodes: Path, out_dir: Path) -> None:
    kept = [r for _, r in sorted(b.latest_successes(b.read_rows(episodes)).items())]
    if not kept:
        raise SystemExit(f"{episodes}: no successful episodes")
    held = [r["seed"] for r in kept if tuple(r["order"]) in b.HELD_OUT]
    if held:
        raise SystemExit(f"{episodes}: seed(s) {held} demonstrate a held-out order")
    spans = [{"episode": r["episode"], "kind": s["kind"], "text": s["text"], "start_time": round(s["start"] * 1e6),
              "end_time": round(s["end"] * 1e6), "camera": None, "source": SOURCE}
             for r in kept for s in r["spans"]]
    said = [{"task": b.task_text(o), "text": t} for o in b.TRAIN_ORDERS for t in wordings.train_wordings(o)]
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(spans, schema=SPANS), out_dir / "sequence_annotations.parquet")
    pq.write_table(pa.Table.from_pylist(said, schema=pa.schema([("task", pa.string()), ("text", pa.string())])),
                   out_dir / "task_paraphrases.parquet")
    (out_dir / "episodes.txt").write_text("".join(f"{r['episode']}\n" for r in kept))
    print(f"{out_dir}: {len(kept)} episodes, {len(spans)} spans")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episodes", type=Path)
    p.add_argument("out_dir", type=Path)
    a = p.parse_args()
    package(a.episodes, a.out_dir)


if __name__ == "__main__":
    main()
