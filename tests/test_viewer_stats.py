import pytest

from mujoco_module.viewer_stats import StageTimes, cpu_seconds


def test_stage_times_report_and_reset():
    t = StageTimes()
    for ms in range(1, 101):
        t.add("render", ms / 1000)
    r = t.snapshot(reset=True)["render"]
    assert r["count"] == 100 and r["median_ms"] == pytest.approx(50.5)
    assert r["p95_ms"] == pytest.approx(95.05)
    assert t.snapshot()["render"]["count"] == 0


def test_cpu_seconds_finds_viam_server_above_uv():
    ps = " 10 1 01:02:03 /usr/bin/viam-server\n 20 10 00:00:01 uv\n 30 20 00:01:05 python\n"
    assert cpu_seconds(ps, pid=30) == {"module": 65.0, "viam_server": 3723.0}
    assert cpu_seconds(" 30 1 00:01:05 python\n", pid=30) == {"module": 65.0, "viam_server": None}
