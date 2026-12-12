"""Render example cells with MuJoCo's classic renderer and with Filament
(MuJoCo 4.0's PBR renderer), side by side, with frame times.

    uv run python examples/render-compare/compare.py [cell.json ...] [--out DIR] [--frames N]

Each cell runs in its own subprocess: camera names repeat across cells, and a
native crash in Filament then costs one cell, not the run."""

from __future__ import annotations

import argparse
import inspect
import io
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
from google.protobuf.json_format import ParseDict
from PIL import Image, ImageDraw
from viam.proto.app.robot import ComponentConfig, Frame
from viam.utils import dict_to_struct

from mujoco_module import models
from mujoco_module import lighting
from mujoco_module.sim import GEOM_GROUP_LOCK, SimManager

DEFAULT_CELLS = [
    ROOT / "examples/vision-pick/vision-pick.json",
    ROOT / "examples/aloha-handover/aloha-handover.json",
]
CAMERA_MODEL = "viam-labs:mujoco-sim:camera"
EXTRA_SIZE = (640, 480)
WARMUP = 20
SETTLE_S = 1.0
JPEG_QUALITY = 90  # as the camera model encodes
# ponytail: picked by eye on a toy scene; tune here and the report records them
QUALITY = {"msaa": 4, "softness": 1.0, "bulb_radius": 0.02, "shadow_map_size": 4096}
VARIANTS = ("classic", "filament", "filament-quality")

MODELS = {
    str(obj.MODEL): obj
    for module in vars(models).values() if inspect.ismodule(module)
    for obj in vars(module).values() if inspect.isclass(obj) and "MODEL" in vars(obj)
}


def component(item: dict) -> ComponentConfig:
    """A config item from an example JSON as the module receives it."""
    cfg = ComponentConfig(name=item["name"], attributes=dict_to_struct(item["attributes"]))
    if "frame" in item:
        frame = item["frame"]
        parsed = {"parent": frame["parent"], "translation": frame.get("translation", {})}
        if "orientation" in frame:
            v = frame["orientation"]["value"]
            parsed["orientation"] = {"vector_degrees": {"x": v["x"], "y": v["y"], "z": v["z"], "theta": v["th"]}}
        if "geometry" in frame:
            g = frame["geometry"]
            parsed["geometry"] = {"box": {"dims_mm": {"x": g["x"], "y": g["y"], "z": g["z"]}}}
            if "translation" in g:
                parsed["geometry"]["center"] = {**g["translation"], "o_z": 1}
        cfg.frame.CopyFrom(ParseDict(parsed, Frame()))
    return cfg


def build_cell(sim: SimManager, path: Path) -> dict[str, dict]:
    """Builds every mujoco-sim component of the cell into sim (installed as
    SimManager's instance). Returns each camera's attributes by name."""
    cfg = json.loads(path.read_text())
    for item in cfg["components"]:
        if item["model"] in MODELS:
            MODELS[item["model"]].new(component(item), {})
    time.sleep(SETTLE_S)
    return {i["name"]: i["attributes"] for i in cfg["components"] if i["model"] == CAMERA_MODEL}


def snapshot(sim: SimManager):
    def take():
        sim.require_world()
        data = mujoco.MjData(sim.model)
        mujoco.mj_copyData(data, sim.model, sim.data)
        return sim.model, data, sim.cfg.lighting
    return sim.run(take)


class Classic:
    """mujoco.Renderer as the module's camera uses it."""

    def __init__(self, model, lights):
        self.model, self.lights, self._renderers = model, lights, {}

    def render(self, data, camera: str, size: tuple[int, int], near_m: float | None) -> np.ndarray:
        renderer = self._renderers.get(size)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=size[1], width=size[0])
            lighting.set_render_flags(renderer.scene, self.lights)
            self._renderers[size] = renderer
        default_near = self.model.vis.map.znear
        if near_m is not None:
            self.model.vis.map.znear = near_m / self.model.stat.extent
        try:
            with GEOM_GROUP_LOCK:
                renderer.update_scene(data, camera=camera)
            return renderer.render().copy()
        finally:
            self.model.vis.map.znear = default_near

    def camera(self, size: tuple[int, int]):
        """The MjvGLCamera of the last render at this size: classic renders mono
        from the average of the two eye cameras, so Filament gets the same."""
        scene = self._renderers[size].scene
        return mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()


class Filament:
    """One mjrf scene of the model; quality adds MSAA and soft shadows."""

    def __init__(self, model, quality: bool):
        from mujoco.studio import window  # noqa: F401  registers Filament's material providers
        from mujoco import mjrf
        from mujoco.rendering.filament.model_scene import ModelScene
        from mujoco.rendering.filament.renderer import Renderer, View

        self._view = View
        self._renderer = Renderer(mjrf.Context(mjrf.ContextConfig()))
        self._scene = ModelScene(self._renderer.context, model, scene=self._renderer.scene("s"))
        if quality:
            self._scene.scene.set_msaa(QUALITY["msaa"])
            for i in range(model.nlight):
                light = self._scene.get_light(i)
                light.set_softness(QUALITY["softness"])
                light.set_bulb_radius(QUALITY["bulb_radius"])
                light.set_shadow_map_size(QUALITY["shadow_map_size"])
        self._buffers: dict[tuple[int, int], np.ndarray] = {}

    def render(self, data, glcam, size: tuple[int, int]) -> np.ndarray:
        name = f"{size[0]}x{size[1]}"
        buffer = self._buffers.get(size)
        if buffer is None:
            buffer = self._buffers[size] = np.zeros((size[1], size[0], 3), np.uint8)
            self._renderer.target(name, buffer)
        with GEOM_GROUP_LOCK:
            self._scene.update(data)
        self._renderer.render([self._view(scene="s", target=name, camera=glcam)])
        return buffer.copy()


def mean_ms(fn, frames: int) -> float:
    for _ in range(WARMUP):
        fn()
    start = time.perf_counter()
    for _ in range(frames):
        fn()
    return (time.perf_counter() - start) / frames * 1000


def jpeg(rgb: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def strip(images: dict[str, np.ndarray | None], size: tuple[int, int]) -> Image.Image:
    """The variants left to right, labelled; a grey panel where one failed."""
    w, h = size
    canvas = Image.new("RGB", (w * len(VARIANTS), h + 20), "white")
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(VARIANTS):
        rgb = images.get(name)
        panel = Image.fromarray(rgb) if rgb is not None else Image.new("RGB", (w, h), "grey")
        canvas.paste(panel, (i * w, 20))
        draw.text((i * w + 4, 4), name if rgb is not None else f"{name} (failed)", fill="black")
    return canvas


def run_cell(sim: SimManager, path: Path, out: Path, frames: int, sizes=None) -> list[dict]:
    """Renders every camera of the cell with each variant, writes a strip per
    camera and size to out/<cell>/, and returns one row per camera, size and
    variant: ms (render), ms_jpeg (render + encode), or error."""
    cams = build_cell(sim, path)
    model, data, lights = snapshot(sim)
    cell_out = out / path.stem
    cell_out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    classic = Classic(model, lights)
    shots: dict[tuple[str, tuple[int, int]], dict] = {}
    for cam, attrs in cams.items():
        near = attrs.get("near_m")
        for size in sizes or dict.fromkeys([(int(attrs.get("width", 640)), int(attrs.get("height", 480))), EXTRA_SIZE]):
            rgb = classic.render(data, cam, size, near)
            shot = shots[(cam, size)] = {"images": {"classic": rgb}, "glcam": classic.camera(size)}
            rows.append({"cell": path.stem, "camera": cam, "size": size, "variant": "classic",
                         "ms": mean_ms(lambda cam=cam, size=size, near=near: classic.render(data, cam, size, near), frames),
                         "ms_jpeg": mean_ms(lambda cam=cam, size=size, near=near: jpeg(classic.render(data, cam, size, near)), frames)})
            strip(shot["images"], size).save(cell_out / f"{cam}-{size[0]}x{size[1]}.png")  # kept if Filament crashes
    classic.close()
    for variant in VARIANTS[1:]:
        try:
            renderer = Filament(model, quality=variant == "filament-quality")
        except Exception:
            error = traceback.format_exc(limit=1).strip().splitlines()[-1]
            rows += [{"cell": path.stem, "camera": cam, "size": size, "variant": variant, "error": error} for cam, size in shots]
            continue
        for (cam, size), shot in shots.items():
            row = {"cell": path.stem, "camera": cam, "size": size, "variant": variant}
            try:
                glcam = shot["glcam"]
                image = renderer.render(data, glcam, size)
                row["ms"] = mean_ms(lambda r=renderer, g=glcam, size=size: r.render(data, g, size), frames)
                row["ms_jpeg"] = mean_ms(lambda r=renderer, g=glcam, size=size: jpeg(r.render(data, g, size)), frames)
                shot["images"][variant] = image
            except Exception:
                row["error"] = traceback.format_exc(limit=1).strip().splitlines()[-1]
            rows.append(row)
        del renderer  # one mjrf.Context alive at a time
    for (cam, size), shot in shots.items():
        strip(shot["images"], size).save(cell_out / f"{cam}-{size[0]}x{size[1]}.png")
    return rows


def write_report(rows: list[dict], failures: dict[str, str], out: Path) -> Path:
    lines = [
        "# Render comparison",
        "",
        f"{platform.platform()}, {platform.machine()}, MuJoCo {mujoco.__version__}, MUJOCO_GL={os.environ.get('MUJOCO_GL', 'unset')}",
        f"Filament quality settings: {QUALITY}",
        "Filament's ambient occlusion and tone mapper (mjrf.RenderOpts) can't be set from Python in MuJoCo 4.0.0.",
        "",
        "| cell | camera | size | variant | ms/frame | ms/frame + JPEG | fps + JPEG |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        size = f"{r['size'][0]}x{r['size'][1]}"
        if "error" in r:
            lines.append(f"| {r['cell']} | {r['camera']} | {size} | {r['variant']} | failed: {r['error']} | | |")
        else:
            lines.append(f"| {r['cell']} | {r['camera']} | {size} | {r['variant']} | {r['ms']:.1f} | {r['ms_jpeg']:.1f} | {1000 / r['ms_jpeg']:.0f} |")
    for cell, why in failures.items():
        lines.append(f"\n**{cell} did not finish:** {why}")
    lines += ["", "## Images", ""]
    for png in sorted(out.glob("*/*.png")):
        lines.append(f"![{png.parent.name}/{png.stem}]({png.relative_to(out)})")
    report = out / "report.md"
    report.write_text("\n".join(lines) + "\n")
    return report


def start_sim() -> SimManager:
    sim = SimManager()
    threading.Thread(target=sim.main_loop, daemon=True).start()
    SimManager._instance = sim
    return sim


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cells", nargs="*", type=Path, default=DEFAULT_CELLS)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)  # child: one cell, rows to stdout
    args = parser.parse_args(argv)
    for cell in args.cells:
        if not cell.is_file():
            parser.error(f"no such cell config: {cell}")
    if args.one:
        rows = run_cell(start_sim(), args.cells[0], args.out, args.frames)
        print("ROWS " + json.dumps(rows))
        sys.stdout.flush()
        os._exit(0)  # the sim and GL threads don't need an orderly shutdown
    rows, failures = [], {}
    for cell in args.cells:
        print(f"rendering {cell.stem} ...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, str(cell), "--out", str(args.out), "--frames", str(args.frames), "--one"],
            capture_output=True, text=True, check=False,
        )
        found = [line for line in proc.stdout.splitlines() if line.startswith("ROWS ")]
        if found:
            rows += json.loads(found[-1][5:])
        else:
            failures[cell.stem] = f"exit code {proc.returncode}; " + (proc.stderr.strip().splitlines() or ["no output"])[-1]
    print(f"wrote {write_report(rows, failures, args.out)}")


if __name__ == "__main__":
    main()
