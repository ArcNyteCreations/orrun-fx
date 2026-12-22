# Paint: the Substance-style painter for fields (one PR)

Owner 2026-12-21 18:35 UTC ("Do it", texturing research thread): build the painter as a Substance 3D Painter-style
workflow made for unified fields, with Blender's texture paint as the floor, as ONE PR on top of Field Paint P1
(`src/orrunfx/paint/`, PR 520). Owner 18:37 UTC: follow the UI bible (Stage with benches). Sources: project files
`orrun-fx/materials/TEXTURING-RESEARCH.md` (gap list items 1-7, P4 = item 8, AI tiers in section 5) and
`orrun-fx/ui/BIBLE.md`.

## Goal

A person can paint a field model the way they would in Substance Painter, without UVs: pick Paint on the rail,
stroke colour, roughness, metal, emission, height, opacity or coat onto the surface with a live brush (mirror,
eraser, brush tips, pressure), stack paint and fill layers in folders, drop smart materials and generators (edge
wear, dirt, dust, position, world normal, ID) with their settings, fill from images (triplanar, planar,
cylindrical, decal, text, a CC0 material folder), and export the result with a named preset (Unreal, Unity,
Blender/Cycles, glTF, USD) as PNG or EXR, optionally in UDIM tiles. The paint stays put when the shape is edited
upstream or the body is posed. An agent can do every one of those through code-mode commands, and AI texturing is
an opt-in plug-in that writes ordinary editable layers. Nothing big downloads unless the person asks.

## Design decisions

1. **Paint layers are recorded strokes, rasterised per texel on every cook.** A `paint` layer holds its strokes
   (dabs `[x, y, z, radius, hardness, flow]`, the channel values, erase, tip, mirror) as data in the Field Paint
   node, and the cook turns them into per-texel values and alpha on the brick tiles (GPU `ps_dabs`, composited
   stroke by stroke). Fields have no fixed texel grid (a re-bake, an edit upstream or a new detail level makes new
   texels), so stored texel arrays would be lost on every shape change; strokes are resolution free, seam free
   across facings and bricks (they live in 3D) and are what P4 needs anyway. Cost: a layer with many strokes
   re-rasterises on each cook; the cook caches the samples and bakes per field, so a stroke costs one stack pass.
2. **Folders** are real groups: the shader saves the channels before the folder (`op 6`), runs the children,
   then mixes back by the folder's opacity times its masks (`op 7`), as Substance composites a folder. Up to 4
   levels deep.
3. **New paint channels** `emission` (linear rgb, the renderer's units), `height` (mm along the normal),
   `opacity` and `coat` (0..1). They write the tiles the renderer already reads: `emission` (f16) and
   `openpbr_mask` (f16: opacity, coat weight, height mm). Stack slots grow from 13 to 19 floats.
4. **Generators** are mask recipes with exposed settings (`{"kind": "generator", "params": {"type": ...}}`),
   expanded into the P1 mask kinds at compile time, so their settings stay editable: `edge_wear`, `dirt`, `dust`,
   `position` (gradient along an axis or a box), `world_normal` (facing with a spread), `id` (a named feature or
   part), `cavity_grime`, `drips` (dirt running down). Smart masks and smart materials save to and load from a
   user shelf folder (`~/.orrunfx/paint/shelf`), beside 20 built-in smart materials.
5. **Texel detail.** Item 4 of the gap list asked for local tile refinement (8 -> 16/32 texels per tile near the
   brush). The brick store holds one tile size per channel, so per-brick sizes are a store format change. This PR
   does the per-object version: the Field Paint node's new `detail` parameter (0 = the store's own size, as P1;
   8, 16 or 32; `-1` = auto: fine enough that the smallest stroke is 3 texels across, capped by a texel budget),
   resampling an import's own tiles to the new size. Per-brick sizes stay on the list (format change).
6. **Fill sources** beyond P1's: `triplanar` (an image along x, y, z with blend sharpness), `planar` (an image on a
   plane: origin, u and v axes, size), `cylindrical` (about an axis), `decal` (= P1 projection from a camera),
   `text` (Qt draws the words to an image in the cache, then a decal or planar fill). A CC0 material folder
   (`*_basecolor/albedo/diffuse`, `*_roughness`, `*_metal(ness)`, `*_normal(_gl/_dx)`, `*_height/displacement`,
   `*_ao`) becomes one fill layer with triplanar sources. All evaluated on the CPU into per-texel arrays (op 4).
7. **Export presets** on top of the existing UV bake (`unified/texture_export.py`): `gltf` and `usd` (as today),
   `unreal` (BaseColor, ORM packed, DirectX normal), `unity` (Albedo + alpha, MetallicSmoothness, OpenGL normal),
   `blender` (Cycles: separate base colour, roughness, metallic, OpenGL normal, linear EXR height and emission).
   `exr=True` writes linear maps as half-float EXR (splatchar's EXR writer, no outside library). `udim=k` bakes
   the atlas at k x k the size and cuts it into tiles 1001.. with the mesh's UVs scaled by k (USD and OBJ carry
   them; glTF has no UDIM and is refused with a reason).
8. **P4: paint follows edits and poses.** Each stroke records its anchor: the recipe shape that owns the surface
   under it and that shape's frame then (its transforms down the recipe tree and its half size). At cook time
   dabs move by `frame_now * frame_then^-1`, so a part moved, rotated, scaled or resized in Edit mode carries its
   paint. On a Character Body a paint layer keeps rest frames as a Sculpt Layer does (`sculpt.body.Frames`): dabs
   painted on the posed body are stored in rest space and mapped to the current pose on each cook.
9. **UI (bible v3).** Paint is a mode on the mode row and the Paint verb in the BUILD group: pure Stage, nothing
   pinned. The brush ring, the mirror plane and the stroke trail are drawn over the shot; a glass Paint box at the
   right edge (as the Sculpt box) holds the tool (Paint, Erase, Pick colour), colour swatch and picker, roughness,
   metal and the other channels to paint, radius, flow, hardness, tip, mirror XYZ, the layer list with folders
   (each row: a colour chip of the layer, its name, kind, opacity, eye), Add (paint layer, fill layer, folder,
   smart material, generator, image fill, material folder), detail, and Export with presets. Every control sends a
   command (one undo step, the same thing an agent can do). The box follows the bible: 12 px text floor, 32 px
   targets, amber for latched, words not colour alone.
10. **AI texturing: opt-in plug-in tiers** (no forced download; owner 2026-12-21 16:26 UTC).
    - Tier 1, code mode: an agent (Claude or a local LLM) writes layers, masks, generators and smart materials
      through the paint commands. `paint_describe` gives a short text read of the stack for it.
    - Tier 2, image-model adapter (`orrunfx/paint/ai.py`): renders depth, normal and ID views of the field from N
      cameras on the CPU, sends them with the prompt to a backend the person configured, and back-projects the
      returned images into one AI layer (`meta.made_by = "ai"` with its recipe; decal fills per view, weighted by
      how squarely each view sees the surface). Backends: `comfyui` (a ComfyUI server the person runs, local or
      remote, with their own workflow JSON; nodes `{depth}`, `{normal}`, `{prompt}` filled in) and `http` (any
      endpoint that takes the images and prompt and returns a PNG, with the person's key). Off by default; a
      hosted endpoint is refused until the person ticks "send views to this service" in the prefs (stored per
      URL), and the box says what leaves the machine.
    - Tier 3, optional local model: components entry for SDXL + depth ControlNet weights (OpenRAIL++; bundle =
      false, accept_licence = true, optional), fetched only from the components dialog when the person asks, and
      used through a local ComfyUI or the `diffusers` runner if installed. Nothing in the installer.

## Scope

In: decisions 1-10; commands for all of it; `paint.slang` ops 6/7, the new channels and brush tips; docs
(`docs/PAINT_ON_BRICKS.md`, `docs/PAINTER_PARITY.md` refreshed for fields, BRIEF refresh in project files);
tests; UI monkey actions; real-app shots on the Obelisk 4090 (pinned).

Out (listed in the parity doc): per-brick tile sizes (store format), filter layers (levels, HSL, blur, warp),
smudge and clone brushes, particle brushes, node-graph fills, strata layered materials, textured import from OBJ,
FBX or USD, high-to-low mesh baking, TRELLIS.2 texturing (needs its own licence and Windows test).

## Acceptance (automated gates)

| # | Gate | Test |
|---|---|---|
| G1 | Stack with folders and the new channels on the GPU matches the numpy reference (max error 1e-3; normals 0.5 deg) | `tests/paint/test_paint_workflow.py` |
| G2 | A paint stroke covers >= 99 % of texels within 0.9 radius of its path and none past 1.05 radius; erase back to the layer below within 1/255 | same |
| G3 | Mirror X: the painted texel set and its mirror agree (IoU >= 0.97) | same |
| G4 | Seams: inside a flat stroke, texels closer than 1.5 texel across facing and brick borders differ by < 2/255 | same |
| G5 | P4 edits: after moving, rotating, scaling and resizing a painted part, IoU of painted texels vs the moved reference >= 0.95; a posed body's stroke stays at the rest spot after re-posing (IoU >= 0.9) | `tests/paint/test_paint_follows.py` |
| G6 | Detail 32 vs 8: a stroke edge is >= 3x sharper (10-90 % width in mm) | test_paint_workflow |
| G7 | Export presets: files and channel packing per preset; EXR reads back within half precision; UDIM tile names and UV ranges; Unreal normal green is Blender's flipped | `tests/paint/test_paint_export.py` |
| G8 | Generators, smart materials (20 built-ins) and fill sources all compile and change the texels they should | test_paint_workflow |
| G9 | AI adapter against a local fake ComfyUI and a fake HTTP endpoint: images and prompt sent, the result lands as one AI layer; nothing is contacted while off; a hosted URL without consent is refused | `tests/paint/test_paint_ai.py` |
| G10 | Components list names the optional model; `pytest tests/components` passes | tests/components |
| G11 | A stroke end to updated tiles on a 256-cell prop within budget (`check_speed`) | test_paint_workflow |
| G12 | UI: Paint mode enters on a shown field, a drag sends one `paint_stroke`, the box lists layers and folders; UI monkey includes the Paint verb and box actions; `ui_lint` passes | `tests/app/test_paint_mode.py`, monkey |
| G13 | Code mode: `api.pyi` regenerated, every new command has a docstring and a test | tests/agent |

Owner looks at real-app shots (Rendered view, 4090) before merge. Fresh-subagent verify against this file at the end,
reported in the PR.

## As built

Everything in decisions 1-10 is in, except where this list says otherwise.

- **Paint over paint** is an "over" composite (old value weighted by its own alpha), not the plain lerp first planned:
  a faint old rim no longer bleeds into new paint.
- **Mirror** happens in the space a stroke is stored in (the shape as it was, or a body's rest pose), then every copy
  moves with the shape or the pose.
- **Generators**: `edge_wear`, `dirt`, `dust`, `cavity_grime`, `position`, `world_normal`, `id`, `thickness`. `drips`
  is not built (needs a flow direction over the surface); `thickness` was added.
- **Detail** is per object, as planned. An import with highlight-direction (`aniso`) tiles keeps its own texel size,
  because directions do not resample.
- **PNG height** is 16-bit; its range and the emission maximum are in `<name>.scales.json`.
- **Rail**: Paint was the last verb still marked "not ready"; the folding of unbuilt verbs is now tested with a stand-in.
  At 200 % zoom the toolbar hides the scene name before any button drops under 32 px.
- **Tests**: G7 and G9 are both in `tests/paint/test_paint_export_ai.py`; G13 is in `test_paint_workflow.py`.

Gates that measure something other than the table says:

- G4: the largest step inside a flat stroke is under 2/255, away from the stroke's soft rim by one BC7 block.
- G5: move, turn and scale are IoU >= 0.95. Resize is the median distance (under 2 cells) and the reach. The posed body
  is the spot's centre (within 15 % of the brush radius) and its reach (within 20 %), not IoU 0.9: a posed body gets new
  tiles, so texels have no one-to-one partner.
- G6: how far a hard stroke's edge strays from the brush's true rim (the staircase), 3 times less at 32 than at 8.
- G11: a 5 cm ball at resolution 256 within 4 s on the software device.
- G12: the UI monkey step is added; the monkey itself runs in CI only.

Fixed on the way (issue 530, also on main): the sims' brick reader asked for `store_child[-1]` at the end of its walk, which
lavapipe loads even with no lane left; it crashed when that address was unmapped (`tests/simkit/test_simkit_bricks.py`).
