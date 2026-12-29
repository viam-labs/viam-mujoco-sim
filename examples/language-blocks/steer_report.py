"""Pass or fail on the steering tests, from steer_eval.py's and eval.py's results.

Usage: uv run python examples/language-blocks/steer_report.py examples/language-blocks/{steer-*-{obey,recover,long},
       eval-*-seen}.jsonl

A run's latest row without an error counts, on its condition's own seeds. Rows with an error say nothing about the
policy and are only counted, as are runs on other seeds.
The thresholds:
  1 obey: at least 80% of the move, block and jaws_or_bin runs, and at least 70% of poses with all three right
  2 no harm (eval.py --condition seen --blocks 3 --seeds 12000-12047): at least 32 of 48
  3 recover: commands beats none by 20 points, McNemar p < 0.05 over the seeds with both
  4 long: blocks_recover places at least one more block on average than full, sign-flip p < 0.05 over the seeds
    with both
A test with fewer than 48 poses or seeds is "incomplete", not passed or failed."""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b
import steer
from steer_eval import LIMIT_S, MIN_TRAVEL_MM, TESTS, obey_case
from report import mcnemar, wilson

PLANNED = 48  # poses or seeds a test is decided on
HARM_SEEDS = range(12000, 12048)
MAIN = ("move", "block", "jaws_or_bin")  # the obey conditions that decide
FLIPS = 10_000
TIE_MM = 1.0  # point: a target this close to the other block's distance counts as the farther
NOT_RESULTS = ("episodes.jsonl", "steer-episodes.jsonl", "steer-dry.jsonl", "probe.jsonl")


def sign_flip(differences: Sequence[float], flips: int = FLIPS, seed: int = 0) -> float:
    """The two-sided p value of paired differences: how often flipping their signs at random gives a sum at least
    as far from 0."""
    rng = random.Random(seed)
    observed = abs(sum(differences)) - 1e-9
    as_far = sum(abs(sum(d if rng.random() < 0.5 else -d for d in differences)) >= observed for _ in range(flips))
    return (as_far + 1) / (flips + 1)  # the signs as observed count too, so never 0


def _rate(k: int, n: int) -> str:
    if not n:
        return "-"
    low, high = wilson(k, n)
    return f"{k / n:.0%} ({low * 100:.0f}-{high * 100:.0f}%)"


def _p(p: float) -> str:
    """A sign-flip p value: at its floor, only a bound."""
    return f"p <= {1 / FLIPS:.4f}" if p <= 1 / FLIPS else f"p = {p:.4f}"


def _verdict(met: bool, n: int) -> str:
    return f"incomplete ({n} of {PLANNED})" if n < PLANNED else "PASS" if met else "FAIL"


def _table(*header: str) -> list[str]:
    return [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]


def _errors(rows) -> int:
    """Runs the controller stopped with an error: scored failures, but look for a fault before the policy."""
    return sum(r.get("ended") == "controller_error" for r in rows)


def _by(runs: dict, controller: str, test: str) -> dict[str, dict[int, dict]]:
    """condition -> seed -> row."""
    out: dict[str, dict[int, dict]] = {}
    for (c, t, condition, seed), row in sorted(runs.items()):
        if (c, t) == (controller, test):
            out.setdefault(condition, {})[seed] = row
    return out


def _farther(seed: int) -> tuple[bool, bool]:
    """Whether a point run's target was the farther of the two blocks of its colour, sideways from the tool at the
    start, and whether the two were a tie (which counts as farther). The start is recomputed from the seed."""
    state, command = obey_case(seed, "point")
    mine = math.dist(state.at[:2], state.blocks[command.target][:2])
    other = next(math.dist(state.at[:2], p[:2]) for n, p in state.blocks.items()
                 if n not in (command.target, state.held) and not steer.bin_of(p)
                 and steer.colour_of(n) == steer.colour_of(command.target))
    return mine > other - TIE_MM, abs(mine - other) < TIE_MM


def _pointing(controller: str, rows: dict[int, dict]) -> str:
    """The point runs by the target's distance: a policy that ignores the point takes the nearer block."""
    split = {False: [], True: []}
    ties = 0
    for seed, row in rows.items():
        farther, tie = _farther(seed)
        split[farther].append(row["success"])
        ties += tie
    near, far = (f"{sum(split[k])}/{len(split[k])}" for k in (False, True))
    return (f"point, {controller}, by the target among the two blocks of its colour: nearer {near}, farther {far} "
            f"(sideways from the tool at the start; a tie within {TIE_MM:.0f} mm counts as farther, {ties} here)")


def _obey(controller: str, conditions: dict) -> list[str]:
    main = [conditions.get(c, {}) for c in MAIN]
    poses = set(main[0]) & set(main[1]) & set(main[2])
    right = sum(all(rows[s]["success"] for rows in main) for s in poses)
    k, n = sum(r["success"] for rows in main for r in rows.values()), sum(len(rows) for rows in main)
    met = bool(poses) and k >= 0.8 * n and right >= 0.7 * len(poses)
    head = (f"Test 1 obedience, {controller}: {_verdict(met, len(poses))}: {k}/{n} runs {_rate(k, n)} "
            f"(interval as if independent; a pose gives three), "
            f"{right}/{len(poses)} poses all three {_rate(right, len(poses))}")
    lines = [head, "", *_table("run", "condition", "command", "success", "rate (95% CI)", "controller errors")]
    for condition in (*MAIN, "still", "point"):
        rows = conditions.get(condition, {}).values()
        total, wins = Counter(r["verb"] for r in rows), Counter(r["verb"] for r in rows if r["success"])
        lines += [f"| {controller} | {condition} | {verb} | {wins[verb]}/{total[verb]} "
                  f"| {_rate(wins[verb], total[verb])} | {_errors(r for r in rows if r['verb'] == verb)} |"
                  for verb in sorted(total)]
    if point := conditions.get("point"):
        lines += ["", _pointing(controller, point)]
    return lines


def _recover(controller: str, conditions: dict) -> list[str]:
    none, commands = conditions.get("none", {}), conditions.get("commands", {})
    paired = set(none) & set(commands)
    only_commands = sum(commands[s]["success"] and not none[s]["success"] for s in paired)
    only_none = sum(none[s]["success"] and not commands[s]["success"] for s in paired)
    gain = 100 * (only_commands - only_none) / len(paired) if paired else 0.0
    p = mcnemar(only_commands, only_none)
    head = (f"Test 3 recovery, {controller}: {_verdict(gain >= 20 - 1e-9 and p < 0.05, len(paired))}: commands "
            f"{gain:+.1f} points over none on {len(paired)} paired seeds, McNemar p = {p:.4f} "
            f"(only commands {only_commands}, only none {only_none})")
    lines = [head, "", *_table("run", "condition", "success", "rate (95% CI)", "controller errors")]
    for condition, rows in (("none", none), ("commands", commands)):
        k = sum(r["success"] for r in rows.values())
        lines.append(f"| {controller} | {condition} | {k}/{len(rows)} | {_rate(k, len(rows))} "
                     f"| {_errors(rows.values())} |")
    return lines


def _gain(conditions: dict, ours: str, theirs: str) -> tuple[float, float, int]:
    """The mean blocks ours places over theirs on the seeds with both, its sign-flip p, and how many seeds."""
    a, z = conditions.get(ours, {}), conditions.get(theirs, {})
    differences = [a[s]["placed"] - z[s]["placed"] for s in sorted(set(a) & set(z))]
    if not differences:
        return 0.0, 1.0, 0
    return sum(differences) / len(differences), sign_flip(differences), len(differences)


def _long(controller: str, conditions: dict) -> list[str]:
    mean, p, n = _gain(conditions, "blocks_recover", "full")
    head = (f"Test 4 long task, {controller}: {_verdict(mean >= 1 - 1e-9 and p < 0.05, n)}: "
            f"blocks_recover places {mean:+.2f} blocks over full on {n} paired seeds, "
            f"sign-flip {_p(p)} ({FLIPS} flips)")
    parts = []  # which of one command at a time and recovery the gain comes from
    for ours, theirs in (("blocks", "full"), ("blocks_recover", "blocks")):
        gain, q, pairs = _gain(conditions, ours, theirs)
        if pairs:
            parts.append(f"Not deciding: {ours} over {theirs} {gain:+.2f} on {pairs} paired seeds, "
                         f"sign-flip {_p(q)}")
    lines = [head, *parts, "", *_table("run", "condition", "runs", "mean blocks placed", "all six", "wrong bin", "lost",
                              "recoveries", "controller errors")]
    for condition in ("full", "blocks", "blocks_recover"):
        if rows := list(conditions.get(condition, {}).values()):
            lines.append(
                f"| {controller} | {condition} | {len(rows)} | {sum(r['placed'] for r in rows) / len(rows):.2f} "
                f"| {sum(r['success'] for r in rows)} | {sum(r['wrong_bin'] for r in rows)} "
                f"| {sum(r['lost'] for r in rows)} | {sum(r['recoveries'] for r in rows)} | {_errors(rows)} |")
    return lines


def _no_harm(controller: str, rows: dict[int, dict]) -> list[str]:
    k = sum(r["success"] for r in rows.values())
    line = f"Test 2 no harm, {controller}: {_verdict(k >= 32, len(rows))}: {k}/{len(rows)} {_rate(k, len(rows))}"
    return [f"{line}, needs 32/48, {_errors(rows.values())} controller errors"]


def _same_seeds(test: str, runs: dict) -> list[str]:
    """Where a test's controllers ran on different seeds, their successes on the ones they share."""
    lines = []
    groups = [("obey", MAIN)] if test == "obey" else [(f"{test} {c}", (c,)) for c in TESTS.get(test, ())]
    for name, conditions in groups:
        mine: dict[str, dict] = {}  # controller -> (condition, seed) -> success
        for (controller, t, condition, seed), row in runs.items():
            if t == test and condition in conditions:
                mine.setdefault(controller, {})[condition, seed] = row["success"]
        if len({frozenset(keys) for keys in mine.values()}) < 2:
            continue
        shared = set.intersection(*(set(keys) for keys in mine.values()))
        each = ", ".join(f"{c} {sum(mine[c][k] for k in shared)}/{len(shared)}" for c in sorted(mine))
        if not shared:
            continue
        lines.append(f"Same seeds only, {name} ({len(shared)} runs): {each}")
    return ["", *lines] if lines else []


def report(rows: list[dict]) -> str:
    runs: dict[tuple, dict] = {}  # (controller, test, condition, seed) -> the latest good row
    errors = left_out = 0
    for row in rows:
        if row["error"]:
            errors += 1
            continue
        if "test" in row:
            if row["seed"] not in TESTS[row["test"]][row["condition"]]:
                left_out += 1  # a rehearsal
                continue
            runs[row["controller"], row["test"], row["condition"], row["seed"]] = row
        elif (row["condition"] == "seen" and not row.get("self_driven") and row["seed"] in HARM_SEEDS
              and len(row["order"]) == 3):
            runs[row["controller"], "harm", "seen", row["seed"]] = row
        else:
            left_out += 1
    grip = ("Grip assist: the README's controller configuration sets squeeze 10 (not read from the config or the "
            "rows). Commands are given and judged from true simulator state.")
    heading = (f"A block command (pick up, put, move above) also passes by heading the right way within "
               f"{LIMIT_S['obey']:.0f} s ({MIN_TRAVEL_MM:.0f} mm of travel towards the block or bin it is judged on), with "
               "nothing lifted or placed; a put with nothing held is never judged on its bin.")
    lines = [grip, heading]
    if errors:
        lines.append(f"{errors} row(s) with an error left out.")
    if left_out:
        lines.append(f"{left_out} run(s) outside the tests' seeds or conditions left out.")
    for test, section in (("obey", _obey), ("harm", _no_harm), ("recover", _recover), ("long", _long)):
        for controller in sorted({k[0] for k in runs if k[1] == test}):
            conditions = _by(runs, controller, test)
            lines += ["", *section(controller, conditions["seen"] if test == "harm" else conditions)]
        if test != "harm":
            lines += _same_seeds(test, runs)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args(argv)
    rows = []
    for path in a.files:
        if not path.exists():
            raise SystemExit(f"{path}: no such file")
        read = b.read_rows(path)
        if path.name in NOT_RESULTS or any("controller" not in r or "condition" not in r for r in read):
            raise SystemExit(f"{path}: not test results: give steer-*-{{obey,recover,long}}.jsonl and "
                             "eval-*-seen.jsonl files")
        rows += read
    print(report(rows))


if __name__ == "__main__":
    main()
