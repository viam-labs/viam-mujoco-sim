"""examples/render-compare/compare.py renders a cell with every variant:
classic always, Filament either renders or says why it couldn't. Filament
runs only on macOS here: on Linux CI (osmesa) it could fail natively and take
the test process with it, which the script's per-cell subprocess guards
against but an in-process test can't."""

import importlib.util
import sys

import numpy as np
from conftest import EXAMPLES, example_path
from PIL import Image


def load_script():
    spec = importlib.util.spec_from_file_location("render_compare", EXAMPLES / "render-compare" / "compare.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_every_variant_renders_or_says_why(running_sim, tmp_path, monkeypatch):
    script = load_script()
    if sys.platform != "darwin":
        monkeypatch.setattr(script, "VARIANTS", ("classic",))
    rows = script.run_cell(running_sim, example_path("vision-pick.json"), tmp_path, frames=2, sizes=[(64, 48)])
    assert {(r["camera"], r["variant"]) for r in rows} == {
        (cam, variant) for cam in ("wrist-cam", "scene-cam") for variant in script.VARIANTS
    }
    for r in rows:
        if r["variant"] == "classic":
            assert "error" not in r and r["ms"] > 0
        else:
            assert ("error" in r) != ("ms" in r)  # rendered, or says why not
    strips = sorted((tmp_path / "vision-pick").glob("*.png"))
    assert [p.name for p in strips] == ["scene-cam-64x48.png", "wrist-cam-64x48.png"]
    panels = {}
    for png in strips:
        arr = np.asarray(Image.open(png))
        cam = png.name.removesuffix("-64x48.png")
        for i, variant in enumerate(script.VARIANTS):
            if any(r["camera"] == cam and r["variant"] == variant and "error" in r for r in rows):
                continue
            panel = arr[20:, i * 64 : (i + 1) * 64]  # below the label
            assert panel.shape == (48, 64, 3) and panel.dtype == np.uint8 and panel.std() > 1, (cam, variant)
            panels[cam, variant] = panel
    for variant in script.VARIANTS[1:]:
        if ("wrist-cam", variant) in panels and ("scene-cam", variant) in panels:
            diff = np.abs(panels["wrist-cam", variant].astype(int) - panels["scene-cam", variant].astype(int))
            assert diff.mean() > 5, f"{variant}: wrist-cam and scene-cam look identical"


def test_the_strip_has_one_panel_per_variant():
    script = load_script()
    rgb = np.full((48, 64, 3), 200, np.uint8)
    image = script.strip({"classic": rgb, "filament": None}, (64, 48))
    assert image.size == (64 * len(script.VARIANTS), 48 + 20)
    assert image.getpixel((10, 40)) == (200, 200, 200)  # classic panel
    assert image.getpixel((64 + 10, 40)) == (128, 128, 128)  # failed filament: grey
