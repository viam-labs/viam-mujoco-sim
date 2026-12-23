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
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from grpclib import GRPCError, Status
from grpclib.exceptions import StreamTerminatedError
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.robot.client import RobotClient

WORLD, VIEWER, ROBOT_CAM = "sim-world", "viewer", "robot-cam"
IMAGE_HZ = 10
STATUS_HZ = 1
RESET_POLL_S = 0.1
TIMEOUT_S = 5.0  # a request that hangs counts as failed
LOST_AFTER_TIMEOUTS = 3  # image requests timing out in a row

LOST = (
    "lost the connection to the machine, so the run is incomplete and nothing was saved. "
    "Check that the machine is online, then run it again"
)
RESTARTED = "the module restarted during the run, so nothing was saved. Run it again"
UNCHECKED = (
    "could not read the module's session at the end, so a restart can't be ruled out "
    "and nothing was saved. Run it again"
)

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
    status_failed: int = 0  # status requests that the machine answered with an error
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

    # cpu_pct covers cpu_seconds, which are totals since each process started
    timing = {k: v for k, v in samples.timing.items() if k != "cpu_seconds"}
    if timing.get("gl_renderer") == 0:  # null again
        timing["gl_renderer"] = None

    return {
        "label": samples.label,
        "seconds": samples.seconds,
        "robot_cam": {
            "fps": len(samples.latencies_s) / samples.seconds,
            "latency_ms": latency,
            "failed": samples.failed,
        },
        "world_status": {"failed": samples.status_failed},
        "real_time_factor_mean": sum(factors) / len(factors) if factors else None,
        "cpu_pct": {p: cpu_pct(p) for p in ("module", "viam_server")},
        "timing": timing or None,
    }


def timed_out(error: Exception) -> bool:
    if isinstance(error, GRPCError):
        return error.status == Status.DEADLINE_EXCEEDED
    return isinstance(error, TimeoutError)


def connection_failed(error: Exception) -> bool:
    """Whether a request failed for want of a connection, rather than being answered."""
    if isinstance(error, GRPCError):
        return error.status in (Status.UNAVAILABLE, Status.DEADLINE_EXCEEDED)
    # OSError takes in TimeoutError, and what a closed socket raises
    return isinstance(error, (OSError, StreamTerminatedError))


def describe(error: Exception) -> str:
    """The error's type and gRPC status, without its text, which can quote the address."""
    name = type(error).__name__
    return f"{name} {error.status.name}" if isinstance(error, GRPCError) else name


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


async def read_session(viewer: Camera) -> str:
    """An id that is new in each module process. A heartbeat from a client that never joined
    changes nothing."""
    command = {"command": "heartbeat", "client_id": "measure.py"}
    return (await viewer.do_command(command, timeout=TIMEOUT_S))["session"]


async def measure(
    world: Generic, viewer: Camera, robot_cam: Camera, label: str, seconds: float
) -> Samples:
    samples = Samples(label)
    # read before the first get_timing and after the last, so a restart can't fall between
    session = await read_session(viewer)
    timing, cpu_started = await read_timing(viewer, reset=True)
    samples.cpu_start = timing["cpu_seconds"]
    start = time.monotonic()
    timeouts = 0  # image requests, in a row

    # A connection that drops and comes back would otherwise leave a low fps that reads as the
    # viewer's doing, so these two end the run by raising.
    async def image() -> None:
        nonlocal timeouts
        sent = time.monotonic()
        try:
            images, _ = await robot_cam.get_images(timeout=TIMEOUT_S)
        except Exception as error:
            timeouts = timeouts + 1 if timed_out(error) else 0
            # one slow image can be the camera's; several, or anything else, is the connection
            if timeouts >= LOST_AFTER_TIMEOUTS or (
                connection_failed(error) and not timed_out(error)
            ):
                raise
            images = []
            if not samples.failed:
                print(f"image request failed (carrying on): {describe(error)}")
        else:
            timeouts = 0
        if images:
            samples.latencies_s.append(time.monotonic() - sent)
        else:
            samples.failed += 1

    async def status() -> None:
        try:
            reply = await world.do_command({"command": "status"}, timeout=TIMEOUT_S)
        except Exception as error:
            if connection_failed(error):
                raise
            samples.status_failed += 1
            print(f"status request failed (carrying on): {describe(error)}")
            return
        samples.real_time_factors.append(reply["real_time_factor"])

    async def images() -> None:
        await poll(IMAGE_HZ, seconds, start, image)
        if timeouts:  # nothing came after it to show that the connection was still there
            raise TimeoutError
        # longer than asked if the last reply was late, so that fps allows for it
        samples.seconds = max(seconds, time.monotonic() - start)

    # status starts a slot late: a reset empties real_time_factor's window, which reads 0
    polls = [
        asyncio.create_task(images()),
        asyncio.create_task(poll(STATUS_HZ, seconds, start, status, first=1)),
    ]
    try:
        await asyncio.gather(*polls)
    finally:
        for task in polls:  # when one gives up, stop the other at once
            task.cancel()
    timing_error = None
    try:
        timing, cpu_ended = await read_timing(viewer, reset=False)
        samples.cpu_end = timing["cpu_seconds"]
        samples.cpu_wall_s = cpu_ended - cpu_started
        samples.timing = timing
    except Exception as error:
        timing_error = describe(error)
    # also what shows that the machine is still there after a failed get_timing
    try:
        session_at_end = await read_session(viewer)
    except Exception as error:
        if connection_failed(error):
            raise
        raise SystemExit(f"{UNCHECKED} ({describe(error)})") from None
    if session_at_end != session:
        raise SystemExit(RESTARTED)
    if timing_error:  # only said of a run that is kept
        print(f"final get_timing failed, so no CPU or timing for this run: {timing_error}")
    return samples


def save(result: str, out: Path) -> None:
    """Prints the result before writing it, so that a failed write doesn't lose the run."""
    print(result)
    try:
        out.write_text(result + "\n")
    except OSError as error:
        raise SystemExit(f"could not write {out}: {error}. The result is printed above")
    print(f"written to {out}")


async def connect(address: str, api_key_id: str, api_key: str) -> RobotClient:
    """Connects without the address or the key ever reaching the output."""
    # the SDK's native library logs the address on stdout when a dial fails, past anything
    # Python can catch. It reads this at the first dial
    os.environ["RUST_LOG"] = "off"
    options = RobotClient.Options.with_api_key(api_key=api_key, api_key_id=api_key_id)
    # and its Python side logs the address when a connection drops mid-run
    options.log_level = logging.CRITICAL + 1
    try:
        return await RobotClient.at_address(address, options)
    except Exception:
        # from None: the SDK's error quotes the address, which is the key if they were swapped
        raise SystemExit(
            "could not connect to the machine. Check that it is online, that the key is valid "
            "and is for this machine, and the order of the arguments: address, key id, key"
        ) from None


def ignore_the_sdks_exit(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """Keeps asyncio from reporting the SystemExit that run() deals with a second time."""
    if not isinstance(context.get("exception"), SystemExit):
        loop.default_exception_handler(context)


async def main(saved: list[Path] | None = None) -> None:
    """Appends the output file to saved once the finished result is in it."""
    asyncio.get_running_loop().set_exception_handler(ignore_the_sdks_exit)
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
    try:
        uuid.UUID(args.api_key_id)
    except ValueError:
        # the SDK's own error echoes the value, which is the key if the two were swapped
        parser.error("the api key id is not a UUID; the order is: address, key id, key")
    args.out.parent.mkdir(parents=True, exist_ok=True)  # fail before the run, not after

    robot = await connect(args.address, args.api_key_id, args.api_key)
    try:
        cameras = {r.name for r in robot.resource_names if r.subtype == "camera"}
        for name, advice in MISSING.items():
            if name not in cameras:
                raise SystemExit(
                    f'this machine has no camera "{name}": {advice}. '
                    "examples/viewer-poc/husky-viewer.json has it"
                )
        world = Generic.from_robot(robot, WORLD)
        try:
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
        except Exception as error:  # by type and status only: its text can quote the address
            what = LOST if connection_failed(error) else "the run failed, so nothing was saved"
            raise SystemExit(f"{what} ({describe(error)})") from None
        # before closing, which can fail and would lose the finished run
        save(json.dumps(summarize(samples), indent=2), args.out)
        if saved is not None:
            saved.append(args.out)
    finally:
        try:
            await robot.close()
        except Exception as error:  # by type only: its text can quote the address
            print(f"closing the connection failed: {type(error).__name__}")


def run() -> None:
    saved: list[Path] = []
    try:
        asyncio.run(main(saved))
    except SystemExit as exit_:
        # The SDK calls sys.exit(), with no code, from its connection check when it can't
        # reconnect. Left alone that ends the process successfully, saying nothing.
        if exit_.code is not None:
            raise
        if not saved:
            raise SystemExit(LOST) from None


if __name__ == "__main__":
    run()
