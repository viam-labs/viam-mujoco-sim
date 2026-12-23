"""The viewer_camera component, and the JSON shapes the browser app is written against."""

import threading
import time
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from viam.proto.app.robot import ComponentConfig, Frame
from viam.resource.registry import Registry
from viam.utils import dict_to_struct, struct_to_dict

import mujoco_module.models  # noqa: F401
from conftest import BLOCK
from mujoco_module.frame_strip import read_strip
from mujoco_module.models import viewer_camera
from mujoco_module.models.camera import MujocoCamera
from mujoco_module.models.viewer_camera import MujocoViewerCamera
from mujoco_module.models.world import MujocoWorld
from test_models import config, run

STATE_KEYS = {
    "joined", "driving", "driver_present", "viewers", "world", "session", "seq", "view", "status",
}


def make(attrs=None, name="viewer"):
    return MujocoViewerCamera.new(config(name, {"world": "sim-world", **(attrs or {})}), {})


@pytest.fixture
def world(running_sim):
    return MujocoWorld.new(config("sim-world", {"props": [BLOCK], "real_time": False}), {})


@pytest.fixture
def viewer(world):
    return make()


def send(viewer, command, **fields):
    """A DoCommand as viam-server delivers it: both ways go through a protobuf Struct."""
    wire = struct_to_dict(dict_to_struct({"command": command, **fields}))
    return struct_to_dict(dict_to_struct(run(viewer.do_command(wire))))


def joined(viewer, client_id="a", **fields):
    return send(viewer, "join", client_id=client_id, **fields)


def image(camera):
    images, _ = run(camera.get_images())
    (named,) = images
    assert named.name == "color"
    return np.asarray(Image.open(BytesIO(named.data)).convert("RGB"))


@pytest.mark.parametrize(
    "attrs,message",
    [
        ({"width": 1000}, "width"),
        ({"width": 320}, "width"),
        ({"width": 624}, "width"),
        ({"height": 721}, "height"),
        ({"height": 14}, "height"),
        ({"fov_deg": 180}, "fov_deg"),
        ({"position": [1, 1, 1], "target": [1, 1, 1]}, "position and target"),
        ({"target": [3, 3, 2]}, "position and target"),  # equals the default position
        ({"position": [1, 1]}, "position"),
        ({"target": "origin"}, "target"),
    ],
)
def test_validate_rejects(attrs, message):
    with pytest.raises(ValueError, match=message):
        MujocoViewerCamera.validate_config(config("v", {"world": "sim-world", **attrs}))


def test_validate_accepts_the_narrowest_width():
    MujocoViewerCamera.validate_config(config("v", {"world": "sim-world", "width": 640}))


def test_validate_rejects_a_frame():
    framed = ComponentConfig(
        name="v", attributes=dict_to_struct({"world": "sim-world"}), frame=Frame(parent="world")
    )
    with pytest.raises(ValueError, match="viewer_camera takes position and target, not a frame"):
        MujocoViewerCamera.validate_config(framed)


def test_validate_depends_on_the_world():
    deps, _ = MujocoViewerCamera.validate_config(config("v", {"world": "sim-world"}))
    assert deps == ["sim-world"]
    with pytest.raises(ValueError, match="world"):
        MujocoViewerCamera.validate_config(config("v", {}))


def test_model_is_registered():
    Registry.lookup_resource_creator(MujocoViewerCamera.API, MujocoViewerCamera.MODEL)
    assert str(MujocoViewerCamera.MODEL) == "viam-labs:mujoco-sim:viewer_camera"


def test_images_carry_the_applied_seq(viewer):
    epoch = joined(viewer)["view"]["epoch"]
    send(viewer, "set_view", client_id="a", seq=7, epoch=epoch,
         position=[2, 2, 2], target=[0, 0, 0])
    rgb = image(viewer)
    assert rgb.shape == (720, 1280, 3)
    assert read_strip(rgb) == 7


def test_whole_numbers_sent_as_floats_work(viewer):
    assert joined(viewer)["view"]["epoch"] == 1
    reply = send(viewer, "set_view", client_id="a", seq=7.0, epoch=1.0,
                 position=[2, 2, 2], target=[0, 0, 0])
    assert reply["seq"] == 7
    assert reply["view"]["position"] == [2, 2, 2]


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"seq": "1"}, "seq"),
        ({"seq": 7.5}, "seq"),
        ({"epoch": "1"}, "epoch"),
        ({"position": None}, "position"),
        ({"target": [0, 0]}, "target"),
        ({"target": [2, 2, 2]}, "differ"),
    ],
)
def test_set_view_rejects_bad_input(viewer, fields, message):
    joined(viewer)
    good = {"seq": 1, "epoch": 1, "position": [2, 2, 2], "target": [0, 0, 0]}
    with pytest.raises(ValueError, match=message):
        send(viewer, "set_view", client_id="a", **{**good, **fields})


@pytest.mark.parametrize("missing", ["seq", "epoch", "position", "target"])
def test_set_view_needs_every_field(viewer, missing):
    joined(viewer)
    fields = {"seq": 1, "epoch": 1, "position": [2, 2, 2], "target": [0, 0, 0]}
    del fields[missing]
    with pytest.raises(ValueError, match=missing):
        send(viewer, "set_view", client_id="a", **fields)


def test_state_shape(viewer, running_sim):
    reply = send(viewer, "heartbeat", client_id="a")
    assert set(reply) == STATE_KEYS
    assert reply["joined"] is False and reply["driver_present"] is False
    assert reply["world"] == "sim-world"
    assert reply["session"] == running_sim.session_id
    assert set(reply["status"]) == {"playing", "sim_time", "real_time_factor", "slips", "warnings"}
    raw = run(viewer.do_command({"command": "heartbeat", "client_id": "a"}))
    assert raw["view"] == {
        "position": [3, 3, 2], "target": [0, 0, 0.5], "follow": None, "epoch": 0
    }
    assert type(raw["view"]["position"]) is list and type(raw["view"]["target"]) is list


def test_one_driver_at_a_time(viewer):
    assert joined(viewer, "a")["driving"] is True
    watcher = joined(viewer, "b")
    assert watcher["driving"] is False and watcher["viewers"] == 2
    assert send(viewer, "take_control", client_id="b")["driving"] is False
    left = send(viewer, "leave", client_id="a")
    assert left["joined"] is False and left["driver_present"] is False
    assert send(viewer, "take_control", client_id="b")["driving"] is True


def test_watch_only_does_not_drive(viewer):
    reply = joined(viewer, watch_only=True)
    assert reply["joined"] is True and reply["driver_present"] is False


def test_follow_and_stop_with_a_json_null(viewer):
    start = joined(viewer)["view"]
    followed = send(viewer, "follow", client_id="a", body="pick_block")["view"]
    assert followed["follow"] == "pick_block" and followed["epoch"] == start["epoch"] + 1
    assert followed["target"] == pytest.approx([-0.3, 0.0, 0.5 - 0.01565], abs=1e-3)
    raw = run(viewer.do_command(struct_to_dict(dict_to_struct(
        {"command": "follow", "client_id": "a", "body": None}))))
    assert raw["view"]["follow"] is None
    assert raw["view"]["target"] == pytest.approx(start["target"], abs=1e-3)


@pytest.mark.parametrize("fields,message", [({}, "body"), ({"body": 3}, "body"), ({"body": 0}, "body"),
                                            ({"body": "nope"}, "no such body")])
def test_follow_rejects(viewer, fields, message):
    joined(viewer)
    with pytest.raises(ValueError, match=message):
        send(viewer, "follow", client_id="a", **fields)


def test_reset_view_returns_to_the_configured_start(world):
    viewer = make({"position": [1, 2, 3], "target": [0, 0, 0]})
    joined(viewer)
    send(viewer, "follow", client_id="a", body="pick_block")
    view = send(viewer, "reset_view", client_id="a")["view"]
    assert view["position"] == [1, 2, 3] and view["target"] == [0, 0, 0]
    assert send(viewer, "heartbeat", client_id="a")["view"] == view


def test_list_followable(viewer):
    assert send(viewer, "list_followable") == {"bodies": ["pick_block"]}


@pytest.mark.parametrize(
    "command", ["heartbeat", "join", "take_control", "leave", "set_view", "follow", "reset_view"]
)
@pytest.mark.parametrize("fields", [{}, {"client_id": ""}])
def test_client_id_is_required(viewer, command, fields):
    with pytest.raises(ValueError, match="client_id"):
        send(viewer, command, **fields)


def test_unknown_command_is_an_error(viewer):
    with pytest.raises(ValueError) as error:
        send(viewer, "zoom", client_id="a")
    for command in ("heartbeat", "join", "take_control", "leave", "set_view", "follow",
                    "reset_view", "list_followable", "get_timing"):
        assert command in str(error.value)


def test_rebuild_keeps_the_driver(viewer):
    epoch = joined(viewer)["view"]["epoch"]
    before = send(viewer, "set_view", client_id="a", seq=1, epoch=epoch,
                  position=[2, 2, 2], target=[0, 0, 0])
    run(viewer.close())
    after = send(make(), "heartbeat", client_id="a")
    assert after["driving"] is True
    assert after["session"] == before["session"]
    assert after["view"] == before["view"] and after["seq"] == 1


def test_frame_rate_is_reported(viewer):
    properties = run(viewer.get_properties())
    assert properties.frame_rate == 30
    assert properties.supports_pcd is False
    intrinsics = properties.intrinsic_parameters
    assert (intrinsics.width_px, intrinsics.height_px) == (1280, 720)
    assert intrinsics.focal_y_px == pytest.approx(360 / np.tan(np.radians(30)))
    assert (intrinsics.center_x_px, intrinsics.center_y_px) == (640, 360)


def test_no_point_cloud(viewer):
    with pytest.raises(NotImplementedError):
        run(viewer.get_point_cloud())


def test_get_timing_counts_and_resets(viewer):
    first = send(viewer, "get_timing")
    assert set(first) == {"stages", "cpu_seconds", "gl_renderer", "renderer"}
    assert first["renderer"] == "classic"
    assert set(first["cpu_seconds"]) == {"module", "viam_server"}
    for _ in range(3):
        image(viewer)
    stats = send(viewer, "get_timing", reset=True)
    assert {stage: s["count"] for stage, s in stats["stages"].items()} == {
        "sim_wait": 3, "wait": 3, "render": 3, "encode": 3
    }
    assert isinstance(stats["gl_renderer"], str) and stats["gl_renderer"]
    after = send(viewer, "get_timing")
    assert all(s["count"] == 0 for s in after["stages"].values())


@pytest.mark.parametrize("off,renderer", [(None, "filament"), ("no device", "classic")])
def test_get_timing_names_the_renderer_that_draws(viewer, running_sim, monkeypatch, off, renderer):
    lights = replace(running_sim.cfg.lighting, renderer="filament")
    monkeypatch.setattr(running_sim, "cfg", replace(running_sim.cfg, lighting=lights))
    monkeypatch.setattr(running_sim, "_filament_off", off)
    assert send(viewer, "get_timing")["renderer"] == renderer


def test_get_timing_answers_without_ps(viewer, monkeypatch):
    def missing():
        raise FileNotFoundError("ps")

    monkeypatch.setattr(viewer_camera, "cpu_seconds", missing)
    reply = run(viewer.do_command({"command": "get_timing"}))
    assert reply["cpu_seconds"] == {"module": None, "viam_server": None}


def test_existing_cameras_keep_streaming(viewer):
    camera = MujocoCamera.new(
        config("cam", {"world": "sim-world", "position": [1, 1, 1], "target": [0, 0, 0]}), {}
    )
    errors, counts = [], {}
    stop = time.monotonic() + 2.0

    def stream(source, shape, key):
        try:
            while time.monotonic() < stop:
                assert image(source).shape == shape
                counts[key] = counts.get(key, 0) + 1
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=stream, args=(source, shape, (source.name, i)))
        for source, shape in ((camera, (480, 640, 3)), (viewer, (720, 1280, 3)))
        for i in range(4)
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 60  # for them all, so a deadlock fails in one minute
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    assert not [t.name for t in threads if t.is_alive()], "streams are stuck"
    assert errors == []
    assert len(counts) == 8


@pytest.mark.parametrize(
    "attrs,message",
    [
        ({"position": [0, 0, 0.5001]}, "at least 1 mm apart"),
        ({"target": [0, 0, 2e6]}, "within 1e6 m"),
    ],
)
def test_validate_rejects_extreme_views(attrs, message):
    with pytest.raises(ValueError, match=f"v: .*{message}"):
        MujocoViewerCamera.validate_config(config("v", {"world": "sim-world", **attrs}))


def test_set_view_rejects_a_view_too_close_to_draw(viewer):
    joined(viewer)
    with pytest.raises(ValueError, match="at least 1 mm apart"):
        send(viewer, "set_view", client_id="a", seq=1, epoch=1,
             position=[0, 0, 1e-320], target=[0, 0, 0])
