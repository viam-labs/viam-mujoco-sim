"""Timings for the browser viewer, to show where the delay from mouse to picture comes from."""

import os
import subprocess
import threading
from collections import deque
from typing import Literal, get_args

import numpy as np

Stage = Literal["sim_wait", "wait", "render", "encode"]

# Bounds memory on a viewer left open for hours; the oldest samples drop out.
_KEEP = 10_000


class StageTimes:
    """Recent durations of each stage of producing a frame.

    Locked because the render thread and request threads add while another thread reads.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seconds: dict[str, deque[float]] = {s: deque(maxlen=_KEEP) for s in get_args(Stage)}

    def add(self, stage: Stage, seconds: float) -> None:
        with self._lock:
            self._seconds[stage].append(seconds)

    def snapshot(self, reset: bool = False) -> dict[str, dict[str, float]]:
        """Count, median and 95th percentile per stage; `reset` starts a new measuring window."""
        # Copy and clear under one lock, so no sample is lost between two windows.
        with self._lock:
            copies = {stage: list(values) for stage, values in self._seconds.items()}
            if reset:
                for values in self._seconds.values():
                    values.clear()
        result = {}
        for stage, values in copies.items():
            median, p95 = np.percentile(values, [50, 95]) * 1000 if values else (0.0, 0.0)
            result[stage] = {"count": len(values), "median_ms": float(median), "p95_ms": float(p95)}
        return result


def _ps_seconds(text: str) -> float:
    """Seconds from ps's `[[dd-]hh:]mm:ss[.cc]` (Linux prints hours, macOS hundredths)."""
    days, _, clock = text.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return int(days or 0) * 86400 + seconds


def cpu_seconds(ps_output: str | None = None, pid: int | None = None) -> dict[str, float | None]:
    """CPU time used so far by this module and by the viam-server that started it.

    `ps_output` and `pid` default to the live process table and this process.
    """
    if ps_output is None:
        ps_output = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,time=,comm="], capture_output=True, text=True, check=True
        ).stdout
    pid = os.getpid() if pid is None else pid
    processes = {}
    for line in ps_output.splitlines():
        # The command comes last because it may contain spaces.
        fields = line.split(None, 3)
        if len(fields) == 4:
            processes[int(fields[0])] = (int(fields[1]), _ps_seconds(fields[2]), fields[3])

    result: dict[str, float | None] = {"module": None, "viam_server": None}
    if pid not in processes:
        return result
    parent, result["module"], _ = processes[pid]
    # Not simply the parent: `uv run` sits between the module and viam-server.
    while parent in processes:
        parent, seconds, command = processes.pop(parent)  # pop, so a cycle cannot loop forever
        if "viam-server" in command:
            result["viam_server"] = seconds
            break
    return result
