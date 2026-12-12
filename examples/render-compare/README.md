# Render comparison

Renders example cells with MuJoCo's classic renderer (what the camera model
uses) and with Filament, MuJoCo 4.0's physically based renderer, from the same
camera poses, and times each.

To render a world's cameras with Filament, set the world's `lighting.renderer` to `"filament"` ([world docs](../../docs/models/world.md#filament)).

```sh
uv run python examples/render-compare/compare.py            # vision-pick and aloha-handover
uv run python examples/render-compare/compare.py examples/pick/ur5e-pick.json --frames 200
```

`showcase.json` is a cell made to show the difference: a still life of metals,
glossy and matte plastics, a glowing strip and a reflective floor under three
coloured spot lights (`assets/scenes/render-showcase.xml`, a scene file the
module can load on any machine). Classic shades the metals like plastic;
Filament reflects their surroundings, grounds objects with soft contact
shadows and blooms the emissive strip.

```sh
uv run python examples/render-compare/compare.py examples/render-compare/showcase.json
```

![The showcase: classic, Filament, Filament quality](showcase.jpg)

The example cells use flat colours under one overhead light, which shows the
least of the difference. To get more from Filament in your own scenes, give
materials `metallic` and `roughness`, use more than one light, and leave light
`intensity` unset: Filament reads it in physical units, and small values
render black.

On Linux, set `MUJOCO_GL=egl` to render on the GPU, as the module does.

It writes `examples/render-compare/out/` (start from an empty one: the report
lists every strip it finds there):

- `<cell>/<camera>-<W>x<H>.png`: classic | filament | filament-quality, side
  by side, at the camera's configured size and at 640×480.
- `report.md`: milliseconds per frame for each camera, size and renderer, with
  and without JPEG encoding (the camera model serves JPEG), plus the images.

Both renderers block until the pixels are read back, so the times compare like
for like. Filament compiles shaders and allocates shadow maps on first use;
the script warms each renderer up before timing. Small differences between
runs are noise: use `--frames 200` for steadier numbers.

`filament-quality` adds 4× MSAA and soft shadows (`QUALITY` in the script). In
MuJoCo 4.0.0, Filament's ambient occlusion and tone-mapper options can't be
set from Python. Filament renders the cells' existing MJCF materials, which
aren't PBR, so this shows the least it can do.
