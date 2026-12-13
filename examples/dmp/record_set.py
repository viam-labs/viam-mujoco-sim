# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "movement-primitives>=0.9",
#     "pytransform3d>=3.6",
#     "numpy>=1.26",
#     "viam-sdk>=0.85.2",
# ]
# ///
"""Record a set of demonstrations into sequences, each with its goal and params, for M3 training.

    uv run examples/dmp/record_set.py drawer|wipe <machine address> <api key id> <api key>
        --capture CTL --recorder NAME [--n N]

drawer: N recordings (default 6) cycling the cabinets left/center/right and drawers 0..2 (no repeats
while N <= 9), each starting from the ready pose moved by up to +-30 mm per axis (random.Random(0),
so the set is reproducible). wipe: N recordings (default 5) over the patch sizes in WIPE_SIZES.

Each recording is record_demo.py's or record_wipe.py's, with the goal (and params) sent to the
recorder. Prints each recording's capture window, then all of them: find the sequence ids from those
windows with list_sequences (filter on the part and tag). Stops at the first recording that fails its
own check (drawer opened < 150 mm, pad compression out of band).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import record_demo as rd
import record_wipe as rw
import wipe_skill as w

CABINETS = ("cabinet-left", "cabinet-center", "cabinet-right")
OFFSET_MM = 30.0
WIPE_SIZES = [(120, 120), (200, 200), (300, 200), (400, 200), (200, 300)]


def drawer_runs(n: int) -> list[tuple[str, int, tuple[float, float, float]]]:
    """(cabinet, drawer, start offset mm) per recording."""
    rng = random.Random(0)
    return [
        (
            CABINETS[i % 3],
            (i % 3 + i // 3) % 3,
            tuple(round(rng.uniform(-OFFSET_MM, OFFSET_MM), 1) for _ in range(3)),
        )
        for i in range(n)
    ]


def wipe_runs(n: int) -> list[tuple[float, float]]:
    return [tuple(map(float, WIPE_SIZES[i % len(WIPE_SIZES)])) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("skill", choices=["drawer", "wipe"])
    ap.add_argument("address")
    ap.add_argument("api_key_id")
    ap.add_argument("api_key")
    ap.add_argument("--capture", required=True, help="capture-control sensor")
    ap.add_argument("--recorder", required=True, help="recorder sensor")
    ap.add_argument("--n", type=int, default=None, help="recordings (default 6 drawer, 5 wipe)")
    args = ap.parse_args()
    conn = (args.address, args.api_key_id, args.api_key, args.capture, args.recorder)
    windows: list[str] = []

    def done(label: str, window: str | None) -> None:
        windows.append(f"{label} {window}")

    if args.skill == "drawer":
        for cab, drawer, off in drawer_runs(6 if args.n is None else args.n):
            label = f"{cab}/drawer_{drawer} offset {list(off)}"
            print(f"recording {label}", flush=True)
            rec = asyncio.run(rd.record(*conn, cab, drawer, off))
            if rec["opened_mm"] < rd.OPENED_MIN_MM:
                raise SystemExit(f"{label}: drawer opened {rec['opened_mm']} mm, below {rd.OPENED_MIN_MM}; "
                                 f"leave out the sequence in window {rec.get('window')}")
            done(label, rec.get("window"))
    else:
        lo, hi = w.COMPRESSION_MM
        for size in wipe_runs(5 if args.n is None else args.n):
            label = f"wipe {size[0]:g}x{size[1]:g}"
            print(f"recording {label}", flush=True)
            rec = asyncio.run(rw.record(*conn, size))
            c = rec["compression_mm"]
            if c is None or c[0] < lo or c[1] > hi:
                raise SystemExit(f"{label}: compression {c} mm outside {w.COMPRESSION_MM}; "
                                 f"leave out the sequence in window {rec.get('window')}")
            done(label, rec.get("window"))
    print("capture windows:")
    print("\n".join(windows))


if __name__ == "__main__":
    main()
