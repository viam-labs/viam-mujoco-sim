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
    for png in strips:
        classic = np.asarray(Image.open(png))[20:, :64]  # below the label, first panel
        assert classic.shape == (48, 64, 3) and classic.std() > 1  # a picture, not a blank


def test_the_strip_has_one_panel_per_variant():
    script = load_script()
    rgb = np.full((48, 64, 3), 200, np.uint8)
    image = script.strip({"classic": rgb, "filament": None}, (64, 48))
    assert image.size == (64 * len(script.VARIANTS), 48 + 20)
    assert image.getpixel((10, 40)) == (200, 200, 200)  # classic panel
    assert image.getpixel((64 + 10, 40)) == (128, 128, 128)  # failed filament: grey
