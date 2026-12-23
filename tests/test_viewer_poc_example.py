"""examples/viewer-poc: the test config, and the arithmetic of measure.py."""

import asyncio
import gc
import importlib.util
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from conftest import EXAMPLES
from google.protobuf.json_format import ParseDict
from grpclib import GRPCError, Status
from grpclib.exceptions import StreamTerminatedError
from viam.robot import client as robot_client
from viam.proto.app.robot import ComponentConfig, Frame
from viam.utils import dict_to_struct

from mujoco_module.models.camera import MujocoCamera
from mujoco_module.models.viewer_camera import MujocoViewerCamera

POC = EXAMPLES / "viewer-poc"
ADDED = {"viewer": MujocoViewerCamera, "robot-cam": MujocoCamera}


def components(path):
    return {c["name"]: c for c in json.loads(path.read_text())["components"]}


def load_script():
    spec = importlib.util.spec_from_file_location("viewer_poc_measure", POC / "measure.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_config_is_the_husky_example_plus_two():
    husky = components(EXAMPLES / "mobile-pick" / "husky-ur5e.json")
    viewer = components(POC / "husky-viewer.json")
    for name, component in husky.items():
        assert viewer[name] == component
    assert set(viewer) - set(husky) == set(ADDED)


@pytest.mark.parametrize("name", ADDED)
def test_config_validates(name):
    item = components(POC / "husky-viewer.json")[name]
    model = ADDED[name]
    assert item["model"] == str(model.MODEL)
    config = ComponentConfig(name=name, attributes=dict_to_struct(item["attributes"]))
    if "frame" in item:
        frame = {k: item["frame"][k] for k in ("parent", "translation")}
        config.frame.CopyFrom(ParseDict(frame, Frame()))
    deps, _ = model.validate_config(config)
    assert list(deps) == ["sim-world"]


def samples(script, **changes):
    values = {
        "label": "run",
        "seconds": 60.0,
        "latencies_s": [0.020] * 600,
        "failed": 0,
        "status_failed": 0,
        "real_time_factors": [0.9, 1.0] * 30,
        "cpu_start": {"module": 10.0, "viam_server": 5.0},
        "cpu_end": {"module": 40.0, "viam_server": 11.0},
        "cpu_wall_s": 60.0,
        "timing": {"renderer": "classic"},
    }
    return script.Samples(**{**values, **changes})


def test_summarize():
    script = load_script()
    result = script.summarize(samples(script))
    assert result["label"] == "run"
    assert result["seconds"] == 60.0
    assert result["robot_cam"]["fps"] == pytest.approx(10.0)
    assert result["robot_cam"]["failed"] == 0
    assert result["world_status"] == {"failed": 0}
    assert result["robot_cam"]["latency_ms"] == pytest.approx({"median": 20.0, "p95": 20.0})
    assert result["real_time_factor_mean"] == pytest.approx(0.95)
    assert result["cpu_pct"] == pytest.approx({"module": 50.0, "viam_server": 10.0})
    assert result["timing"] == {"renderer": "classic"}


# the SDK decodes JSON null as 0
@pytest.mark.parametrize("unknown", [0, None])
@pytest.mark.parametrize("end", ["cpu_start", "cpu_end"])
def test_summarize_unknown_viam_server_cpu(unknown, end):
    script = load_script()
    cpu = {"module": 10.0 if end == "cpu_start" else 40.0, "viam_server": unknown}
    result = script.summarize(samples(script, **{end: cpu}))
    assert result["cpu_pct"] == {"module": pytest.approx(50.0), "viam_server": None}


def test_summarize_failed_images():
    script = load_script()
    result = script.summarize(samples(script, latencies_s=[0.020] * 450, failed=150))
    assert result["robot_cam"]["fps"] == pytest.approx(7.5)
    assert result["robot_cam"]["failed"] == 150
    assert result["robot_cam"]["latency_ms"]["median"] == pytest.approx(20.0)


def test_summarize_nothing_completed():
    script = load_script()
    result = script.summarize(samples(script, latencies_s=[], failed=600, real_time_factors=[]))
    assert result["robot_cam"]["fps"] == 0.0
    assert result["robot_cam"]["latency_ms"] == {"median": None, "p95": None}
    assert result["real_time_factor_mean"] is None


@pytest.mark.parametrize(
    "now,expected",
    [
        (0.02, 10.1),  # early: wait for the slot
        (0.1, 10.1),  # exactly on time
        (0.105, 10.105),  # late: at once, no skipped slot
        (0.35, 10.35),  # very late: still one request, not a burst
    ],
)
def test_next_send(now, expected):
    script = load_script()
    assert script.next_send(10.0, 10.0 + now, 0.1) == pytest.approx(expected)


def test_next_send_recovers_after_one_slow_reply():
    script = load_script()
    sent, times = 0.0, [0.0]
    for latency in (0.02, 0.25, 0.02, 0.02):
        sent = script.next_send(sent, sent + latency, 0.1)
        times.append(sent)
    # the slot after the late send is timed from it
    assert times == pytest.approx([0.0, 0.1, 0.35, 0.45, 0.55])


def test_summarize_timing_leaves_out_unknowns():
    script = load_script()
    timing = {
        "stages": {},
        "renderer": "classic",
        "gl_renderer": 0,  # null, as the SDK decodes it
        "cpu_seconds": {"module": 40.0, "viam_server": 0},
    }
    result = script.summarize(samples(script, timing=timing))
    assert result["timing"] == {"stages": {}, "renderer": "classic", "gl_renderer": None}


def test_swapped_key_arguments_are_not_echoed(monkeypatch, capsys, tmp_path):
    script = load_script()
    key, key_id = "not-a-real-secret", "00000000-0000-0000-0000-000000000000"
    argv = ["measure.py", "machine.example", key, key_id, "--label", "x"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(script.main())
    assert exit_info.value.code != 0
    printed = "".join(capsys.readouterr()) + str(exit_info.value)
    assert "UUID" in printed
    assert key not in printed and key_id not in printed


FAKE_ID = "00000000-0000-0000-0000-000000000000"


def arguments(script_args, out):
    return [*script_args, "--now", "--label", "x", "--out", str(out)]


@pytest.mark.parametrize("swapped", [False, True])
def test_a_failed_connection_prints_no_argument(swapped, tmp_path):
    # a real dial, to a port nothing listens on, in its own process: the SDK's
    # native library writes to the process's streams, past anything Python captures
    address, key = "127.0.0.1:1", "fake-key-not-a-secret"
    if swapped:
        address, key = key, address
    done = subprocess.run(
        [
            sys.executable,
            str(POC / "measure.py"),
            *arguments([address, FAKE_ID, key], tmp_path / "x.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "RUST_LOG": "debug"},  # the script has to override it
    )
    assert done.returncode != 0
    assert "could not connect" in done.stderr
    for argument in (address, FAKE_ID, key):
        assert argument not in done.stdout and argument not in done.stderr


def connecting(script, monkeypatch, tmp_path, at_address):
    """Makes main() ready to run with `at_address` for RobotClient's."""
    monkeypatch.setenv("RUST_LOG", "")  # main() sets it; this puts it back
    monkeypatch.setattr(script.RobotClient, "at_address", at_address)
    out = tmp_path / "x.json"
    argv = ["measure.py", *arguments(["machine.example", FAKE_ID, "fake-key"], out)]
    monkeypatch.setattr(sys, "argv", argv)
    return out


def test_a_connection_error_is_not_quoted(monkeypatch, capsys, tmp_path):
    script = load_script()
    levels = []

    async def fail(address, options):
        levels.append(options.log_level)
        raise ConnectionError(f"Unable to establish a connection to {address}")

    connecting(script, monkeypatch, tmp_path, fail)
    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(script.main())
    assert "could not connect" in str(exit_info.value)
    assert "key is valid and is for this machine" in str(exit_info.value)
    # from None: the SDK's error would otherwise be printed with any traceback
    assert exit_info.value.__suppress_context__ and exit_info.value.__cause__ is None
    printed = "".join(capsys.readouterr()) + str(exit_info.value)
    assert "machine.example" not in printed and "fake-key" not in printed
    # the SDK logs the address when it loses the connection mid-run
    assert levels[0] > logging.CRITICAL and os.environ["RUST_LOG"] == "off"


def test_a_failed_close_keeps_the_finished_run(monkeypatch, capsys, tmp_path):
    script = load_script()
    saved_at_close = []

    class Robot:
        resource_names = tuple(SimpleNamespace(name=n, subtype="camera") for n in ADDED)

        async def close(self):
            saved_at_close.append(out.exists())
            raise ConnectionError("lost machine.example")

    async def connect(address, options):
        return Robot()

    async def finished(*args):
        return samples(script)

    out = connecting(script, monkeypatch, tmp_path, connect)
    monkeypatch.setattr(script.Generic, "from_robot", lambda robot, name: None)
    monkeypatch.setattr(script.Camera, "from_robot", lambda robot, name: None)
    monkeypatch.setattr(script, "measure", finished)
    asyncio.run(script.main())
    assert saved_at_close == [True]
    assert json.loads(out.read_text())["label"] == "run"
    assert "machine.example" not in "".join(capsys.readouterr())


async def lose_the_connection():
    """Runs the SDK's own connection check against a machine that has gone away. It gives up
    by calling sys.exit() from its task."""

    async def gone(*args, **kwargs):
        raise ConnectionError("lost machine.example")

    nothing = SimpleNamespace(reset=lambda: None)
    client = SimpleNamespace(
        _client=SimpleNamespace(ResourceNames=gone),
        _connected=True,
        _address="machine.example",
        _options=SimpleNamespace(dial_options=None),
        _sessions_client=nothing,
        _close_channel=lambda: None,
    )
    await robot_client.RobotClient._check_connection(client, 0.01, 0.01)


def running(script, monkeypatch, tmp_path, *, world, monitor=None, close=None, now=True):
    """Makes script.run() ready against a fake machine."""

    class Robot:
        resource_names = tuple(SimpleNamespace(name=n, subtype="camera") for n in ADDED)

        async def close(self):
            if close:
                await close()

    class Viewer:
        async def do_command(self, command, **kwargs):
            return await world(command)

        async def get_images(self, **kwargs):
            await world({"command": "image"})
            return ["image"], None

    async def connect(address, options):
        robot = Robot()
        if monitor:
            robot.monitor = asyncio.create_task(monitor())  # RobotClient keeps its task too
        return robot

    async def do_command(command, **kwargs):
        return await world(command)

    async def gone(*args, **kwargs):
        raise ConnectionError("lost machine.example")

    out = connecting(script, monkeypatch, tmp_path, connect)
    monkeypatch.setattr(script, "IMAGE_HZ", 20)
    monkeypatch.setattr(script, "STATUS_HZ", 10)
    if not now:
        sys.argv.remove("--now")
    sys.argv += ["--seconds", "0.3"]
    monkeypatch.setattr(robot_client, "_dial_inner", gone)
    monkeypatch.setattr(
        script.Generic, "from_robot", lambda *args: SimpleNamespace(do_command=do_command)
    )
    monkeypatch.setattr(script.Camera, "from_robot", lambda *args: Viewer())
    return out


REPLY = {"sim_time": 1.0, "real_time_factor": 0.9, "cpu_seconds": {}, "session": "a"}


async def answers(command):
    return REPLY


def lost(exit_info, capsys, caplog, out):
    """The run ended with the one message about a lost connection, and nothing saved."""
    message = exit_info.value.code
    assert isinstance(message, str)  # printed, and the exit code is 1
    assert "lost the connection" in message and "run it again" in message
    assert not out.exists()
    gc.collect()  # asyncio reports an unretrieved task exception when the task is freed
    assert "never retrieved" not in caplog.text
    printed = "".join(capsys.readouterr()) + caplog.text + message
    for secret in ("machine.example", "fake-key", FAKE_ID, "written to"):
        assert secret not in printed


@pytest.mark.parametrize("now", [False, True], ids=["waiting", "measuring"])
def test_the_sdk_giving_up_on_the_connection(now, monkeypatch, capsys, caplog, tmp_path):
    script = load_script()

    async def hangs_after_start(command):
        if command["command"] == "heartbeat" or command.get("reset"):
            return REPLY
        await asyncio.sleep(60)

    out = running(
        script,
        monkeypatch,
        tmp_path,
        world=hangs_after_start,
        monitor=lose_the_connection,
        now=now,
    )
    # as RobotClient.at_address does with the script's options.log_level
    caplog.set_level(logging.CRITICAL + 1, logger=robot_client.LOGGER.name)
    with pytest.raises(SystemExit) as exit_info:
        script.run()
    lost(exit_info, capsys, caplog, out)


@pytest.mark.parametrize("now", [False, True], ids=["waiting", "measuring"])
def test_a_request_failing_before_the_sdk_notices(now, monkeypatch, capsys, caplog, tmp_path):
    script = load_script()
    calls = []

    async def dies(command):
        calls.append(command)
        if len(calls) > 2:
            raise ConnectionError("lost machine.example")
        return REPLY

    out = running(script, monkeypatch, tmp_path, world=dies, now=now)
    with pytest.raises(SystemExit) as exit_info:
        script.run()
    lost(exit_info, capsys, caplog, out)


def test_giving_up_after_the_result_is_saved_is_a_success(monkeypatch, capsys, tmp_path):
    script = load_script()

    async def slow_close():
        await asyncio.wait_for(lose_the_connection(), 30)

    out = running(script, monkeypatch, tmp_path, world=answers, close=slow_close)
    script.run()  # returns, so the exit code is 0
    assert json.loads(out.read_text())["label"] == "x"


def test_ctrl_c_is_still_an_interrupt(monkeypatch, tmp_path):
    script = load_script()

    async def interrupted(command):
        signal.raise_signal(signal.SIGINT)
        await asyncio.sleep(60)

    out = running(script, monkeypatch, tmp_path, world=interrupted)
    with pytest.raises(KeyboardInterrupt):
        script.run()
    assert not out.exists()


def fails(kind, when, error):
    """A machine whose requests of one kind fail on the calls numbered in `when`."""
    count = []

    async def world(command):
        if command["command"] == kind:
            count.append(command)
            if len(count) in when:
                raise error
        return REPLY

    return world


def ran(script, monkeypatch, tmp_path, world, seconds=0.25):
    out = running(script, monkeypatch, tmp_path, world=world)
    sys.argv += ["--seconds", str(seconds)]
    script.run()
    return out


@pytest.mark.parametrize(
    "kind,when,error",
    [
        ("image", [2], OSError("machine.example")),
        ("image", [2], StreamTerminatedError("machine.example")),
        ("image", [2], GRPCError(Status.UNAVAILABLE, "machine.example")),
        ("image", [2, 3, 4], TimeoutError()),
        ("image", [5], TimeoutError()),  # the last of the run
        ("image", [5], GRPCError(Status.DEADLINE_EXCEEDED, "machine.example")),
        ("status", [1], OSError("machine.example")),
        ("status", [1], TimeoutError()),
        ("status", [1], GRPCError(Status.DEADLINE_EXCEEDED, "machine.example")),
    ],
    ids=[
        "os",
        "stream",
        "unavailable",
        "images-time-out",
        "last-image-times-out",
        "last-image-deadline",
        "status-os",
        "status-timeout",
        "deadline",
    ],
)
def test_a_connection_failure_while_measuring_abandons_the_run(
    kind, when, error, monkeypatch, capsys, caplog, tmp_path
):
    script = load_script()
    with pytest.raises(SystemExit) as exit_info:
        ran(script, monkeypatch, tmp_path, fails(kind, when, error))
    lost(exit_info, capsys, caplog, tmp_path / "x.json")


@pytest.mark.parametrize(
    "kind,when,error,failed,status_failed",
    [
        ("image", [2], TimeoutError(), 1, 0),
        ("image", [1, 2, 4], TimeoutError(), 3, 0),  # never three in a row, nor the last
        ("image", [2, 3, 4], GRPCError(Status.UNKNOWN, "no frame"), 3, 0),
        ("status", [1], GRPCError(Status.UNKNOWN, "busy"), 0, 1),
        ("status", [1, 2], ValueError("busy"), 0, 2),
    ],
)
def test_a_failed_request_on_a_live_machine_is_carried_on(
    kind, when, error, failed, status_failed, monkeypatch, capsys, tmp_path
):
    script = load_script()
    out = ran(script, monkeypatch, tmp_path, fails(kind, when, error))
    result = json.loads(out.read_text())
    assert result["robot_cam"]["failed"] == failed
    assert result["world_status"] == {"failed": status_failed}
    named = type(error).__name__
    if isinstance(error, GRPCError):
        named += f" {error.status.name}"
    assert f"{kind} request failed (carrying on): {named}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "world,named",
    [
        (
            fails("get_timing", [1], GRPCError(Status.UNKNOWN, "at machine.example")),
            "GRPCError UNKNOWN",
        ),
        (fails("get_timing", [1], ValueError("at machine.example")), "ValueError"),
        (fails("none", [], None), "KeyError"),  # its reply is emptied below
    ],
    ids=["grpc", "other", "missing-key"],
)
def test_an_error_that_is_not_the_connection_is_not_called_one(
    world, named, monkeypatch, capsys, tmp_path
):
    script = load_script()
    if named == "KeyError":

        async def world(command):
            return {}

    with pytest.raises(SystemExit) as exit_info:
        ran(script, monkeypatch, tmp_path, world)
    message = exit_info.value.code
    assert "nothing was saved" in message and named in message
    assert "lost the connection" not in message
    assert "machine.example" not in message + "".join(capsys.readouterr())
    assert not (tmp_path / "x.json").exists()


def machine(session_at_end="a", replaced=None, final_timing=None, final_heartbeat=None):
    """A machine whose CPU time only goes up. `replaced` is when its module process is, and
    the other two are errors that the run's last get_timing and heartbeat fail with."""
    state = {"session": "a", "heartbeats": 0}

    async def world(command):
        if command["command"] == "heartbeat":
            state["heartbeats"] += 1
            if state["heartbeats"] == 2:
                if final_heartbeat:
                    raise final_heartbeat
                if session_at_end != "a":
                    state["session"] = session_at_end
        if command["command"] != "get_timing":
            return {**REPLY, "session": state["session"]}
        start = command["reset"]
        if start and replaced == "before the first get_timing":
            state["session"] = "b"
        if not start:
            if final_timing:
                raise final_timing
            if replaced == "after the final get_timing":
                state["session"] = "b"
        cpu = 3.0 if start else 4.0
        return {**REPLY, "cpu_seconds": {"module": cpu, "viam_server": cpu}}

    return world


@pytest.mark.parametrize(
    "changes",
    [
        {"session_at_end": "b"},
        {"replaced": "before the first get_timing"},
        {"replaced": "after the final get_timing"},
        {"session_at_end": "b", "final_timing": GRPCError(Status.UNKNOWN, "no")},
    ],
    ids=["during", "before-first-timing", "after-last-timing", "final-timing-fails"],
)
def test_a_new_module_process_rejects_the_run(changes, monkeypatch, tmp_path):
    script = load_script()
    with pytest.raises(SystemExit) as exit_info:
        ran(script, monkeypatch, tmp_path, machine(**changes))
    assert "restarted" in exit_info.value.code
    assert not (tmp_path / "x.json").exists()


@pytest.mark.parametrize(
    "error,named",
    [
        (GRPCError(Status.UNKNOWN, "at machine.example"), "GRPCError UNKNOWN"),
        (ValueError("at machine.example"), "ValueError"),
    ],
    ids=["grpc", "other"],
)
@pytest.mark.parametrize("final_timing", [None, ValueError("no")], ids=["timing", "no-timing"])
def test_an_unreadable_final_session_rejects_the_run(
    final_timing, error, named, monkeypatch, capsys, tmp_path
):
    script = load_script()
    world = machine(final_heartbeat=error, final_timing=final_timing)
    with pytest.raises(SystemExit) as exit_info:
        ran(script, monkeypatch, tmp_path, world)
    message = exit_info.value.code  # a string: printed, and the exit code is 1
    assert "restart" in message and "nothing was saved" in message and named in message
    assert "machine.example" not in message + "".join(capsys.readouterr())
    assert not (tmp_path / "x.json").exists()


def test_a_connection_lost_at_the_final_heartbeat_is_called_that(
    monkeypatch, capsys, caplog, tmp_path
):
    script = load_script()
    error = ConnectionError("lost machine.example")
    with pytest.raises(SystemExit) as exit_info:
        ran(script, monkeypatch, tmp_path, machine(final_heartbeat=error))
    lost(exit_info, capsys, caplog, tmp_path / "x.json")


def test_a_failed_final_timing_needs_only_the_session(monkeypatch, capsys, tmp_path):
    script = load_script()
    inner = machine(final_timing=TimeoutError())
    failed = []

    async def world(command):
        # from the final get_timing on, the world answers status with an error
        if command["command"] == "status" and failed:
            raise GRPCError(Status.UNKNOWN, "busy")
        try:
            return await inner(command)
        except TimeoutError:
            failed.append(command)
            raise

    out = ran(script, monkeypatch, tmp_path, world)  # returns, so the exit code is 0
    result = json.loads(out.read_text())
    assert failed
    assert result["timing"] is None
    assert result["cpu_pct"] == {"module": None, "viam_server": None}
    assert "final get_timing failed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [ConnectionError("lost machine.example"), TimeoutError()],
    ids=["lost", "timeout"],
)
def test_a_connection_still_gone_after_the_final_timing_is_lost(
    error, monkeypatch, capsys, caplog, tmp_path
):
    script = load_script()
    world = machine(final_timing=error, final_heartbeat=error)
    with pytest.raises(SystemExit) as exit_info:
        ran(script, monkeypatch, tmp_path, world)
    assert "final get_timing failed" not in capsys.readouterr().out  # nothing is kept
    lost(exit_info, capsys, caplog, tmp_path / "x.json")


def test_the_same_module_process_keeps_the_cpu_figures(monkeypatch, tmp_path):
    script = load_script()
    out = ran(script, monkeypatch, tmp_path, machine())
    assert json.loads(out.read_text())["cpu_pct"]["module"] > 0


def test_a_failed_final_timing_leaves_nulls(monkeypatch, capsys, tmp_path):
    script = load_script()
    error = GRPCError(Status.UNKNOWN, "at machine.example")
    out = ran(script, monkeypatch, tmp_path, machine(final_timing=error))
    result = json.loads(out.read_text())
    assert result["cpu_pct"] == {"module": None, "viam_server": None}
    assert result["timing"] is None
    assert result["robot_cam"]["fps"] > 0
    printed = capsys.readouterr().out
    assert "GRPCError UNKNOWN" in printed and "machine.example" not in printed


# A real RPC server for measure.py's real RobotClient. On its fifth image it does `mode`.
SERVER = """
import asyncio, os, sys, time
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.media.video import CameraMimeType, NamedImage
from viam.proto.common import ResponseMetadata
from viam.rpc.server import Server

PORT, MODE = int(sys.argv[1]), sys.argv[2]
calls = {"image": 0, "get_timing": 0, "heartbeat": 0}


class World(Generic):
    async def do_command(self, command, **kwargs):
        return {"sim_time": time.time(), "real_time_factor": 0.9}


class Cam(Camera):
    async def get_images(self, **kwargs):
        calls["image"] += 1
        if calls["image"] == 5 and MODE == "restart":
            os.execv(sys.executable, [sys.executable, __file__, str(PORT), "ok"])
        if calls["image"] == 5 and MODE == "freeze":
            time.sleep(1.5)
        return [NamedImage("a", b"x", CameraMimeType.JPEG)], ResponseMetadata()

    async def get_image(self, **kwargs): raise NotImplementedError
    async def get_point_cloud(self, **kwargs): raise NotImplementedError
    async def get_properties(self, **kwargs): raise NotImplementedError

    async def do_command(self, command, **kwargs):
        kind = command["command"]
        calls[kind] += 1
        if kind == "heartbeat":
            return {"session": "b" if MODE == "replaced" and calls[kind] == 2 else "a"}
        return {"cpu_seconds": {"module": 10.0 + calls[kind], "viam_server": 5.0 + calls[kind]}}



async def main():
    # in here: Server binds to the running loop
    await Server([World("sim-world"), Cam("viewer"), Cam("robot-cam")]).serve("localhost", PORT)


asyncio.run(main())
"""

# measure.py as run from the command line, but dialling without TLS or WebRTC
CLIENT = """
import importlib.util, sys
from viam.robot.client import RobotClient
from viam.rpc.dial import DialOptions

real = RobotClient.at_address


async def at_address(address, options):
    options.dial_options = DialOptions(insecure=True, disable_webrtc=True)
    return await real(address, options)


RobotClient.at_address = at_address
spec = importlib.util.spec_from_file_location("measure", sys.argv.pop(1))
measure = importlib.util.module_from_spec(spec)
sys.modules["measure"] = measure
spec.loader.exec_module(measure)
measure.TIMEOUT_S = 0.5
measure.run()
"""


# mode: how long to measure for, and what measure.py says if it rejects the run
SERVER_CASES = {
    "ok": (1, None),
    "restart": (3, "lost the connection"),  # long enough for the server to be back
    "freeze": (3, "lost the connection"),
    "replaced": (1, "restarted"),
}


def against_a_server(mode, directory):
    """measure.py's run against a server of its own: the address, the result and the file."""
    with socket.socket() as free:
        free.bind(("localhost", 0))
        port = free.getsockname()[1]
    (directory / f"{mode}.py").write_text(SERVER)
    server = subprocess.Popen(
        [sys.executable, str(directory / f"{mode}.py"), str(port), mode],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            with socket.socket() as probe:
                if not probe.connect_ex(("localhost", port)):
                    break
            assert server.poll() is None and time.monotonic() < deadline, "the server didn't start"
            time.sleep(0.05)
        address, out = f"localhost:{port}", directory / f"{mode}.json"
        arguments_ = arguments([address, FAKE_ID, "fake-key"], out)
        seconds = str(SERVER_CASES[mode][0])
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                CLIENT,
                str(POC / "measure.py"),
                *arguments_,
                "--seconds",
                seconds,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.kill()
        server.wait()
    return address, done, out


@pytest.fixture(scope="module")
def server_runs(tmp_path_factory):
    """All of them at once: each is mostly waiting for processes to start and to dial."""
    directory = tmp_path_factory.mktemp("servers")
    with ThreadPoolExecutor(len(SERVER_CASES)) as pool:
        runs = {mode: pool.submit(against_a_server, mode, directory) for mode in SERVER_CASES}
    return runs


@pytest.mark.parametrize("mode", SERVER_CASES)
def test_against_a_server(mode, server_runs):
    address, done, out = server_runs[mode].result()
    said = SERVER_CASES[mode][1]
    printed = done.stdout + done.stderr
    assert address not in printed and "fake-key" not in printed
    if said is None:
        assert done.returncode == 0, printed
        assert json.loads(out.read_text())["robot_cam"]["failed"] == 0
    else:
        assert done.returncode == 1, printed
        assert said in done.stderr
        assert not out.exists()


def test_save_prints_even_when_the_write_fails(capsys, tmp_path):
    script = load_script()
    with pytest.raises(SystemExit) as exit_info:
        script.save('{"label": "x"}', tmp_path)  # a directory
    assert "could not write" in str(exit_info.value)
    assert '{"label": "x"}' in capsys.readouterr().out


def test_a_failed_final_get_timing_keeps_the_run():
    script = load_script()

    class World:
        async def do_command(self, command, **kwargs):
            return {"sim_time": 1.0, "real_time_factor": 0.9}

    class Viewer:
        async def do_command(self, command, **kwargs):
            if command["command"] == "heartbeat":
                return {"session": "a"}
            if not command["reset"]:
                raise ConnectionError("gone")
            return {"cpu_seconds": {"module": 10.0, "viam_server": 5.0}}

    class Camera:
        async def get_images(self, **kwargs):
            return ["image"], None

    run = asyncio.run(script.measure(World(), Viewer(), Camera(), "x", 1.2))
    result = script.summarize(run)
    assert result["robot_cam"]["fps"] > 0
    assert result["robot_cam"]["latency_ms"]["median"] is not None
    assert result["real_time_factor_mean"] == pytest.approx(0.9)
    assert result["cpu_pct"] == {"module": None, "viam_server": None}
    assert result["timing"] is None
