"""examples/viewer-poc: the test config, and the arithmetic of measure.py."""

import asyncio
import gc
import importlib.util
import json
import logging
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
from conftest import EXAMPLES
from google.protobuf.json_format import ParseDict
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
    if not now:
        sys.argv.remove("--now")
    sys.argv += ["--seconds", "0.3"]
    monkeypatch.setattr(robot_client, "_dial_inner", gone)
    monkeypatch.setattr(
        script.Generic, "from_robot", lambda *args: SimpleNamespace(do_command=do_command)
    )
    monkeypatch.setattr(script.Camera, "from_robot", lambda *args: Viewer())
    return out


REPLY = {"sim_time": 1.0, "real_time_factor": 0.9, "cpu_seconds": {}}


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
        if command == {"command": "get_timing", "reset": True}:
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
