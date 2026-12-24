"""A Markdown table of eval.py's results (and expert.py's ceiling.jsonl), with paired comparisons.

Usage: uv run python examples/language-blocks/report.py examples/language-blocks/{eval-*,ceiling}.jsonl
       [--seeds 10000-10049]

Only runs on --seeds count, the evaluation seeds unless given: the baseline check writes to the same files.

A run is a controller, "(self-driven)" if so, or the expert. Runs with an error say nothing about the policy:
they are left out and counted. A trial is a seed and its order; its latest run without an error counts."""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b

Z = 1.959964  # 95%


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval of k successes in n."""
    p, z2 = k / n, Z * Z / n
    middle, half = p + z2 / 2, Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n))
    return max(0.0, (middle - half) / (1 + z2)), min(1.0, (middle + half) / (1 + z2))


def mcnemar(only_a: int, only_b: int) -> float:
    """The exact two-sided McNemar p value from the pairs only one side succeeded on."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def report(rows: list[dict]) -> str:
    trials: dict[tuple, dict] = {}  # (condition, run, seed, order) -> row
    for row in rows:
        run = row["controller"] + (" (self-driven)" if row["self_driven"] else "")
        key = row["condition"], run, row["seed"], tuple(row["order"])
        if not row["error"] or key not in trials or trials[key]["error"]:
            trials[key] = row
    conditions = sorted({k[0] for k in trials})
    runs = sorted({k[1] for k in trials})
    success = ["| condition | blocks | run | success | rate (95% CI) | blocks placed | new block picked | errors |",
               "|---|---|---|---|---|---|---|---|"]
    paired = ["| condition | blocks | runs | pairs | first only | second only | McNemar p |",
              "|---|---|---|---|---|---|---|"]
    for condition, length in itertools.product(conditions, (1, 2, 3, None)):
        blocks = "all" if length is None else str(length)
        scored: dict[str, dict] = {}  # run -> (seed, order) -> success
        for run in runs:
            mine = [r for k, r in trials.items()
                    if k[:2] == (condition, run) and length in (None, len(k[3]))]
            if not mine:
                continue
            good = [r for r in mine if not r["error"]]
            scored[run] = {(r["seed"], tuple(r["order"])): r["success"] for r in good}
            wins, n = sum(r["success"] for r in good), len(good)
            rate, placed, picked = "-", "-", "-"
            if n:
                low, high = wilson(wins, n)
                rate = f"{wins / n:.0%} ({low * 100:.0f}-{high * 100:.0f}%)"
                placed = f"{sum(r['correct'] for r in good)}/{sum(len(r['order']) for r in good)}"
                if condition == "steer" and all("picked" in r for r in good):
                    picked = f"{sum(r['steered'] and r['picked'] == r['order'][0] for r in good)}/{n}"
            success.append(f"| {condition} | {blocks} | {run} | {wins}/{n} | {rate} | {placed} | {picked} "
                           f"| {len(mine) - n} |")
        for first, second in itertools.combinations(scored, 2):
            shared = scored[first].keys() & scored[second].keys()
            if not shared:
                continue
            a = sum(scored[first][k] and not scored[second][k] for k in shared)
            c = sum(scored[second][k] and not scored[first][k] for k in shared)
            paired.append(f"| {condition} | {blocks} | {first} vs {second} | {len(shared)} | {a} | {c} "
                          f"| {mcnemar(a, c):.3f} |")
    mixed = sorted({(c, run) for c, run, seed, order in trials
                    if sum(k[:3] == (c, run, seed) for k in trials) > 1})
    warnings = [f"Warning: {run} has several orders on one seed under {c}: its rows mix runs with different --blocks."
                for c, run in mixed]
    return "\n".join([*success, "", *paired, *([""] if warnings else []), *warnings])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--seeds", default=b.EVAL_SEEDS)
    a = p.parse_args(argv)
    rows = []
    for path in a.files:
        if not path.exists():
            raise SystemExit(f"{path}: no such file")
        read = b.read_rows(path)
        if any("controller" not in r or "condition" not in r for r in read) or path.name in ("episodes.jsonl",
                                                                                            "probe.jsonl"):
            raise SystemExit(f"{path}: not an evaluation: give eval-*.jsonl and ceiling.jsonl files")
        rows += read
    seeds = b.seeds(a.seeds)
    kept = [r for r in rows if r["seed"] in seeds]
    print(report(kept))
    if len(kept) < len(rows):
        print(f"\n{len(rows) - len(kept)} run(s) outside seeds {a.seeds} left out.")


if __name__ == "__main__":
    main()
