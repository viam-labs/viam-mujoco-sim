"""examples/viewer-poc: the test config, and the arithmetic of measure.py."""

import importlib.util
import json

import pytest
from conftest import EXAMPLES
from google.protobuf.json_format import ParseDict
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
