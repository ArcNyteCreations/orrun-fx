# Painting fields

Texture painting works on the unified field's own tiles: every level-0 tile texel of a brick facing is a paint
sample. There is no UV unwrap; UVs appear only when a painted field is exported. Plan and gates:
`docs/plans/field-painter.md`; feature checklist against Substance and Blender: `docs/PAINTER_PARITY.md`.

## In the app: Paint mode

Show a field (a field model, an import, a Character Body), then pick **Paint** on the mode row or the Paint verb
(BUILD group). Paint is pure Stage (UI bible v3): nothing is pinned; the glass Paint box sits on the Stage's right.

- **Drag** on the surface to paint the lit channels (Colour, Rough, Metal, Height, Glow) into the active paint
  layer, or a new one. The stroke's wet paint shows along the path; on release it is one `paint_stroke`.
- **E** eraser (on the active paint layer), **I** pick colour, **F** radius (move, click to keep), **X** mirror
  across X (Y and Z in the box), **N** next stroke starts a new layer, **Tab** back to Object mode.
- The box: tool, colour, channels and their values, flow, hardness, radius, tip (round, square, spatter, grain,
  chalk), mirror, the layers (top first; folders indent theirs; each row says its kind, opacity and strokes, with a
  colour chip), **Add** (paint layer, fill, folder, smart material, generator mask, image fill, material folder,
  save to shelf), **Layer** (show/hide, move, put in a folder, rename, remove), opacity, **Detail** (texels a
  tile side), **Export** (presets, EXR, UDIM) and **AI** (texture from a prompt, setup).

Every control is a command, one undo step, the same thing an agent sends.

## Pieces

| Piece | Where |
|---|---|
| Field Paint node (`field_paint`): the stack as JSON (fill, paint and folder layers), cooked on every upstream change; `detail` param | `core/paint_nodes.py`, `paint/node.py` |
| Samples: texel positions and normals on the zero set, bakes (curvature, AO, cavity, thickness); tiles relaid at 16 or 32 texels for detail | `paint/surface.py`, `paint.slang` `ps_surface`, `ps_bakes` |
| Stack on the GPU (layers, folders, masks, fills, blends; 19 channel floats), matching a numpy reference | `paint/stack.py`, `paint.slang` `ps_stack` |
| Strokes: recorded dabs rasterised per texel each cook (tips, mirror, eraser) | `paint/strokes.py`, `paint.slang` `ps_dabs` |
| Paint follows edits (shape anchors) and poses (body rest frames) | `paint/anchors.py`, `paint/node.py` `dab_mapper` |
| Generators (edge wear, dirt, dust, cavity grime, position, world normal, id, thickness) | `paint/generators.py` |
| Fill sources on the CPU (triplanar, planar, cylindrical images; text; PBR map folders) | `paint/fills.py` |
| Smart materials (20 built-ins) and the person's shelf | `paint/smart.py` |
| Export presets (glTF, USD, Unreal, Unity, Blender; EXR, UDIM) | `paint/export.py` |
| AI texturing adapter (opt-in) and the optional local model runner | `paint/ai.py`, `paint/ai_local.py` |
| Commands (`paint_*`, 23) | `paint/commands.py` |
| Paint mode and its box | `app/paint_mode.py`, `app/paint_panel.py` |

The layer model is splatchar's (`packages/splatchar/src/splatchar/paint`): same masks, blend modes and smart
materials, so a stack written for a character package paints a field too. Albedo is linear ACEScg; tiles store
sRGB colour (BC7), roughness + metal (BC5), normals (BC5), `aniso` (f16), `emission` (f16, linear) and
`openpbr_mask` (f16: opacity, coat weight, height in mm). The last three are written only where they differ from
their defaults.

## Channels

albedo, roughness, metal, specular, normal, anisotropy + tangent, emission, height (mm, signed), opacity, coat.

## Machined finishes

`grooves` is a fill source for marks left by tools: brushing (`linear`), lathe turning (`turned`), face milling
(`milled`) and weld ripples (`weld`), with a `noise` (streaks) or `periodic` profile. It drives roughness, the
normal (the marks' slope) and the anisotropy tangent along the marks, after Raymond et al. 2016 with Gabor-like
streaks (Lagae et al. 2009). Smart materials: `brushed_aluminium`, `turned_steel`, `milled_aluminium`, `weld_bead`.

## Paint that follows

A stroke records the recipe shape under it and that shape's frame (its transforms up the recipe tree and its half
size). Each cook moves its dabs by frame now x frame then^-1: a part moved, turned, scaled or resized carries its
paint. On a Character Body a paint layer keeps rest frames, as a Sculpt Layer does: painted on a posed body, a
stroke is stored at rest and follows every later pose. Imports with no recipe keep their strokes in place.

## Detail

`detail` 0 keeps the surface's own tiles (8 texels a side on a new field); 8, 16 or 32 relay them finer (4x and
16x the texels of 8); -1 picks from the finest brush stroke (at least 3 texels across, within 16M texels).

## AI texturing (opt-in)

Off until the person sets a backend in the Paint box (AI > Set Up AI Texturing), stored in
`~/.orrunfx/paint/ai_backends.json` (keys never stored: give the name of an environment variable):

- `comfyui`: a ComfyUI server; an API-format workflow with `{depth}`, `{normal}`, `{mask}`, `{prompt}`, `{seed}`.
- `http`: an endpoint that takes the views and the prompt as multipart and answers a PNG (or JSON `{"image"}`).
- `local`: the optional component `paint-ai-sdxl` (SDXL + depth ControlNet, about 13 GB; Help > Components).

A backend on another machine is refused until the person ticks "send views to this service". The result is one
folder of projected layers (`meta.made_by = "ai"` and its recipe), editable like any other. An agent can also
make the pictures itself: `paint_ai_views` writes depth, normal and mask views, `paint_ai_texture(images=...)`
projects pictures made anywhere.

## Tests

`tests/paint` (lavapipe on CI): `test_paint_bricks.py` (P1), `test_paint_workflow.py` (folders, channels,
strokes, mirror, seams, detail, generators, fills, speed), `test_paint_follows.py`, `test_paint_export_ai.py`.
In the app: `tests/app/test_paint_mode.py` (runs `paint_bench.py`). Real-app shots: `tests/app/paint_bench.py`
with `ORRUNFX_PAINT_SHOTS=<dir>` (vk-viewport workflow on the 4090) and `tests/app/paint_shots.py`.
