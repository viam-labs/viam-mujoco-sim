"""A Markdown table of eval.py's results (and expert.py's ceiling.jsonl), with paired comparisons.

Usage: uv run python examples/language-blocks/report.py examples/language-blocks/{eval-*,ceiling}.jsonl
       [--seeds 10000-10049]

Only runs on --seeds count, the evaluation seeds unless given: the baseline check writes to the same files.

A run is a controller, "(self-driven)" if so, or the expert. Runs with an error say nothing about the policy:
they are left out, and every such attempt is counted. A trial is a seed and its order; its latest run without an
error counts. "controller errors" are scored failures where the controller stopped with an error mid-run. In the
"sequential" regime the arm waits at rest between chunks: the column gives the runs that were ever in it and the
mean share of their status polls that were.

Where one run has several of steps, seen and wording, they are also paired by seed and order: "difference" is the
first's success rate less the second's over those pairs. Rows that record picks add, for these three conditions,
success at each position in the order (among runs that placed all the blocks before it), the lifts of a block other
than the next one wanted, and medians of the time closed on nothing and of the run. The position columns count a block
that went in and bounced out, and the wrong-block picks count lifting a binned block again."""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b

Z = 1.959964  # 95%
COMPARED = ("steps", "seen", "wording")  # the same seed and --blocks give these the same layout and order


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval of k successes in n."""
    p, z2 = k / n, Z * Z / n
    middle, half = p + z2 / 2, Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n))
    return max(0.0, (middle - half) / (1 + z2)), min(1.0, (middle + half) / (1 + z2))


def mcnemar(only_a: int, only_b: int) -> float:
    """The exact two-sided McNemar p value from the pairs only one side succeeded on."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def said(of: list, known: list, text) -> str:
    """A cell from the runs that have a value: the rest are unknown, never zero."""
    if not known:
        return "unknown"
    missing = len(of) - len(known)
    return text(known) + (f" ({missing} unknown)" if missing else "")


def timing(good: list[dict]) -> tuple[str, str]:
    """The sequential regime and starved ticks cells. A run without a value is unknown, never zero."""

    def known(key: str) -> list[dict]:
        return [r for r in good if r.get(key) is not None]

    return (said(good, known("sequential_seen"), lambda k: f"{sum(r['sequential_seen'] for r in k)}/{len(k)} runs, "
                 f"{sum(r['sequential_fraction'] for r in k) / len(k):.0%} of polls"),
            said(good, known("starved_ticks"), lambda k: f"{sum(r['starved_ticks'] for r in k) / len(k):.1f}"))


def between_conditions(trials: dict[tuple, dict]) -> list[str]:
    """The table pairing the conditions of each run, or nothing."""
    table = []
    runs = sorted({k[1] for k in trials})
    for (first, second), length, run in itertools.product(
            itertools.combinations(COMPARED, 2), (1, 2, 3, None), runs):
        a, z = ({k[2:]: r["success"] for k, r in trials.items()
                 if k[:2] == (condition, run) and length in (None, len(k[3])) and not r["error"]}
                for condition in (first, second))
        shared = a.keys() & z.keys()
        if not shared:
            continue
        only_first = sum(a[k] and not z[k] for k in shared)
        only_second = sum(z[k] and not a[k] for k in shared)
        table.append(f"| {first} vs {second} | {length or 'all'} | {run} | {len(shared)} | {only_first} "
                     f"| {only_second} | {100 * (only_first - only_second) / len(shared):+.0f} "
                     f"| {mcnemar(only_first, only_second):.3f} |")
    if not table:
        return []
    return ["| conditions | blocks | run | pairs | first only | second only | difference (points) | McNemar p |",
            "|---|---|---|---|---|---|---|---|", *table]


def by_position(trials: dict[tuple, dict]) -> list[str]:
    """The table of where in the order runs got to, or nothing if no row records picks."""
    good = [r for r in trials.values() if r["condition"] in COMPARED and not r["error"]]
    if not any("picks" in r for r in good):
        return []
    header = ("run", "condition", "blocks", "1st block", "2nd block", "3rd block", "wrong-block picks",
              "median empty closed s", "median seconds")
    table = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    runs = sorted({k[1] for k in trials})
    for run, condition, length in itertools.product(runs, COMPARED, (1, 2, 3, None)):
        mine = [r for k, r in trials.items()
                if k[:2] == (condition, run) and length in (None, len(k[3])) and not r["error"]]
        if not mine:
            continue
        positions = []
        for n in (1, 2, 3):
            reached = [r for r in mine if len(r["order"]) >= n and r["correct"] >= n - 1]
            positions.append(f"{sum(r['correct'] >= n for r in reached)}/{len(reached)}" if reached else "-")
        # a pick without "wanted" can't be judged, so neither can its run
        picked = [r["picks"] for r in mine if all("wanted" in p for p in r.get("picks", [{}]))]
        empty = [r["empty_closed_s"] for r in mine if r.get("empty_closed_s") is not None]
        seconds = [r["seconds"] for r in mine if "seconds" in r]

        def median(values: list) -> str:
            return f"{statistics.median(values):.1f}"

        cells = (run, condition, str(length or "all"), *positions,
                 said(mine, picked, lambda v: str(sum(p["colour"] != p["wanted"] for picks in v for p in picks))),
                 said(mine, empty, median), said(mine, seconds, median))
        table.append(f"| {' | '.join(cells)} |")
    note = "The position columns count a block that went in and bounced out; wrong-block picks count "
    return [*table, "", note + "lifting a binned block again."]


def report(rows: list[dict]) -> str:
    trials: dict[tuple, dict] = {}  # (condition, run, seed, order) -> row
    attempts: list[tuple] = []  # the trial of every row with an error
    for row in rows:
        run = row["controller"] + (" (self-driven)" if row["self_driven"] else "")
        key = row["condition"], run, row["seed"], tuple(row["order"])
        if row["error"]:
            attempts.append(key)
        if not row["error"] or key not in trials or trials[key]["error"]:
            trials[key] = row
    conditions = sorted({k[0] for k in trials})
    runs = sorted({k[1] for k in trials})
    header = ("condition", "blocks", "run", "success", "rate (95% CI)", "blocks placed", "controller errors",
              "not steered", "wrong block before steering", "bounced out", "sequential regime",
              "starved ticks per run", "errors")
    success = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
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
            steer = condition == "steer"
            rate, placed = "-", "-"
            if n:
                low, high = wilson(wins, n)
                rate = f"{wins / n:.0%} ({low * 100:.0f}-{high * 100:.0f}%)"
                if not steer:  # a steering run ends at the lift: nothing is placed
                    placed = f"{sum(r['correct'] for r in good)}/{sum(len(r['order']) for r in good)}"
            crashed = sum(r.get("ended") == "controller_error" for r in good)
            unsteered = sum(r.get("ended") == "timeout_unsteered" for r in good) if steer else "-"
            early = sum(r.get("ended") == "wrong_block_unsteered" for r in good) if steer else "-"
            bounced = "-" if steer else sum(r.get("ended") == "bounced_out" for r in good)
            errors = sum(k[:2] == (condition, run) and length in (None, len(k[3])) for k in attempts)
            sequential, starved = timing(good)
            success.append(f"| {condition} | {blocks} | {run} | {wins}/{n} | {rate} | {placed} | {crashed} "
                           f"| {unsteered} | {early} | {bounced} | {sequential} | {starved} | {errors} |")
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
    more = [line for table in (between_conditions(trials), by_position(trials)) if table for line in ("", *table)]
    return "\n".join([*success, "", *paired, *more, *([""] if warnings else []), *warnings])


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
