"""Measures whether an open viewer slows the simulation or a robot camera that
shares its render thread.

Usage: uv run python examples/viewer-poc/measure.py <machine address> <api key id> <api key>
           --label <text> --out <file.json> [--seconds 60] [--now]

It waits for the world to be reset (mobile_pick.py's first step), then for
--seconds polls robot-cam at 10 Hz and the world's status at 1 Hz, and writes
the results to --out. --now starts at once instead of waiting.
"""

import argparse
import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.robot.client import RobotClient

WORLD, VIEWER, ROBOT_CAM = "sim-world", "viewer", "robot-cam"
IMAGE_HZ = 10
STATUS_HZ = 1
RESET_POLL_S = 0.1
TIMEOUT_S = 5.0  # a request that hangs counts as failed

MISSING = {
    VIEWER: (
        'add a camera named "viewer" (model viam-labs:mujoco-sim:viewer_camera, attributes '
        '{"world": "sim-world"}). It is needed for get_timing even with no browser open'
    ),
    ROBOT_CAM: 'add a camera named "robot-cam" (model viam-labs:mujoco-sim:camera)',
}


@dataclass
class Samples:
    """What one run recorded."""

    label: str
    seconds: float = 0.0  # measured, from the first image request
    latencies_s: list[float] = field(default_factory=list)  # of completed images
    failed: int = 0  # image requests that didn't complete
    real_time_factors: list[float] = field(default_factory=list)
    cpu_start: dict[str, Any] = field(default_factory=dict)  # get_timing's cpu_seconds
    cpu_end: dict[str, Any] = field(default_factory=dict)
    cpu_wall_s: float = 0.0  # wall time between those two readings
    timing: dict[str, Any] = field(default_factory=dict)  # get_timing at the end


def summarize(samples: Samples) -> dict[str, Any]:
    latency: dict[str, float | None] = {"median": None, "p95": None}
    if samples.latencies_s:
        median, p95 = np.percentile(samples.latencies_s, [50, 95]) * 1000
        latency = {"median": float(median), "p95": float(p95)}
    factors = samples.real_time_factors

    def cpu_pct(process: str) -> float | None:
        start, end = samples.cpu_start.get(process), samples.cpu_end.get(process)
        # 0 is unknown too: the SDK decodes the null that get_timing sends as 0
        if not start or not end:
            return None
        return (end - start) / samples.cpu_wall_s * 100

    return {
        "label": samples.label,
        "seconds": samples.seconds,
        "robot_cam": {
            "fps": len(samples.latencies_s) / samples.seconds,
            "latency_ms": latency,
            "failed": samples.failed,
        },
        "real_time_factor_mean": sum(factors) / len(factors) if factors else None,
        "cpu_pct": {p: cpu_pct(p) for p in ("module", "viam_server")},
        "timing": samples.timing,
    }


def next_send(last_sent: float, now: float, period: float) -> float:
    """When to send the next request, given when the last one was sent and its reply arrived
    (now): a period after that send, or at once if that has passed. Nothing is made up later."""
    return max(last_sent + period, now)


async def poll(hz: int, seconds: float, start: float, request, first: int = 0) -> None:
    """Awaits request() at up to hz a second, one at a time, from slot first until
    seconds after start."""
    send_at = start + first / hz
    while send_at < start + seconds - 1e-6:  # the margin absorbs float error in the sum
        await asyncio.sleep(max(0.0, send_at - time.monotonic()))
        await request()
        # from the scheduled time, not the actual one, so that late wake-ups don't add up
        send_at = next_send(send_at, time.monotonic(), 1 / hz)


async def wait_for_reset(world: Generic) -> None:
    previous = -math.inf
    while True:
        status = await world.do_command({"command": "status"}, timeout=TIMEOUT_S)
        if status["sim_time"] < previous:
            return
        previous = status["sim_time"]
        await asyncio.sleep(RESET_POLL_S)


async def read_timing(viewer: Camera, reset: bool) -> tuple[dict[str, Any], float]:
    """get_timing, and when it was read."""
    before = time.monotonic()
    timing = await viewer.do_command({"command": "get_timing", "reset": reset}, timeout=TIMEOUT_S)
    return dict(timing), (before + time.monotonic()) / 2


async def measure(
    world: Generic, viewer: Camera, robot_cam: Camera, label: str, seconds: float
) -> Samples:
    samples = Samples(label)
    timing, cpu_started = await read_timing(viewer, reset=True)
    samples.cpu_start = timing["cpu_seconds"]
    start = time.monotonic()

    async def image() -> None:
        sent = time.monotonic()
        try:
            images, _ = await robot_cam.get_images(timeout=TIMEOUT_S)
        except Exception as error:
            images = []
            if not samples.failed:
                print(f"image request failed (carrying on): {error!r}")
        if images:
            samples.latencies_s.append(time.monotonic() - sent)
        else:
            samples.failed += 1

    async def status() -> None:
        try:
            reply = await world.do_command({"command": "status"}, timeout=TIMEOUT_S)
        except Exception as error:
            print(f"status request failed (carrying on): {error!r}")
            return
        samples.real_time_factors.append(reply["real_time_factor"])

    async def images() -> None:
        await poll(IMAGE_HZ, seconds, start, image)
        # longer than asked if the last reply was late, so that fps allows for it
        samples.seconds = max(seconds, time.monotonic() - start)

    # status starts a slot late: a reset empties real_time_factor's window, which reads 0
    await asyncio.gather(images(), poll(STATUS_HZ, seconds, start, status, first=1))
    samples.timing, cpu_ended = await read_timing(viewer, reset=False)
    samples.cpu_end = samples.timing["cpu_seconds"]
    samples.cpu_wall_s = cpu_ended - cpu_started
    return samples


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("address")
    parser.add_argument("api_key_id")
    parser.add_argument("api_key")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--label", required=True, help="what this run is, e.g. no-viewer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--now", action="store_true", help="don't wait for a world reset")
    args = parser.parse_args()
    if not args.seconds > 0:
        parser.error("--seconds must be more than 0")
    args.out.parent.mkdir(parents=True, exist_ok=True)  # fail before the run, not after

    robot = await RobotClient.at_address(
        args.address,
        RobotClient.Options.with_api_key(api_key=args.api_key, api_key_id=args.api_key_id),
    )
    try:
        cameras = {r.name for r in robot.resource_names if r.subtype == "camera"}
        for name, advice in MISSING.items():
            if name not in cameras:
                raise SystemExit(
                    f'this machine has no camera "{name}": {advice}. '
                    "examples/viewer-poc/husky-viewer.json has it"
                )
        world = Generic.from_robot(robot, WORLD)
        if not args.now:
            print("waiting for a world reset: start mobile_pick.py now")
            await wait_for_reset(world)
        print(f"measuring for {args.seconds:g} s")
        samples = await measure(
            world,
            Camera.from_robot(robot, VIEWER),
            Camera.from_robot(robot, ROBOT_CAM),
            args.label,
            args.seconds,
        )
    finally:
        await robot.close()
    result = json.dumps(summarize(samples), indent=2)
    args.out.write_text(result + "\n")
    print(result)
    print(f"written to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
