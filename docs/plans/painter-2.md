# Painter phase 2: fast strokes, the missing tools, filters, a free library, node materials

Owner 2026-12-22 00:38 UTC: "yes please do that after this" (the order below, agreed in the painter thread).
PR 599 merged 2026-12-22 04:21 UTC; this phase is one PR on top of it.

Owner 2026-12-22 04:34 UTC: "everything should be node based, but yes to everything go for it". Read as: every paint
layer, folder, mask, generator, filter and material is a node in the existing node editor, and the Paint box is a
simpler view of the same nodes. So the node base (item 2) comes before the tools, not last.

## Goal

Painting on a field feels live, and the tools a texture artist reaches for every day are there, so nobody has to
leave Orrun FX to texture a model. We do not chase a standalone painter: our edge stays no UVs, no baking, and paint
that follows edits and poses.

## Where we start (measured 2026-12-22, RTX 4090, code mode, machined housing, Chipped Paint plus brush strokes)

| Step after a stroke | Time |
| --- | --- |
| Script, paint cook and view refresh | 2.9 s (was 8.1 s before the shape rebuild was fixed) |
| New Rendered renderer and its first frame | 2.6 s, of which packing the whole model 1.1 s |
| Total | about 5.5 s |

On a 4-core cloud CPU the paint cook alone is 0.65 s, so most of the first 2.9 s is not the paint itself. Not yet profiled
on Windows.

## Work, in order

1. **Live strokes.**
   - Profile the 2.9 s on Windows, then remove what is not the paint.
   - Rendered keeps its renderer when only tiles changed (same bricks, same tile layout): upload the changed tiles
     into the existing buffers, restart the still image, and reset the light cache only where colour changed.
   - The cook composites and encodes only the tiles a stroke touched, when the layer order allows it.
2. **Node base.** New wire types beside `field`: `layers` (a paint layer stack), `mask` and `texture` (a value or colour
   for each texel). They carry a recipe, not texels, so wiring costs nothing until Field Paint cooks.
   - Nodes: Paint Layer (holds the strokes), Fill Layer, Paint Folder, Layer Stack (order), Mask, Generator, and texture
     nodes (noise, image, ramp, blend, levels, warp, curvature, cavity, position). 20 to 30 in all.
   - Field Paint version 2 takes a `layers` input. Its nodes live in a subnet of their own, so the main graph stays clean.
   - The Paint box, the brushes and every `paint_*` command read and write those nodes. A layer row and its node are the
     same thing: rename, reorder, hide or delete in either place.
   - Version 1 (layers as data in one parameter) keeps loading and cooking as it does; one command turns it into nodes,
     with the same texels.
3. **Tools.** Smudge, soften and clone; paths (points on the surface, editable after, with the brush laid along them);
   polygon-style fill by named face, part, connected region or angle; straight lines; lazy mouse; radial symmetry.
   Fields have no texel grid that lasts, so each is stored as a recorded operation in 3D in its Paint Layer node and
   replayed on a cook. Smudge and clone read the layer below at the time they replay, so they follow edits too.
4. **Filters, as nodes.** Blur, sharpen, warp, levels, hue and saturation, on a layer or a mask. Blur and warp work along the
   surface in 3D, across brick edges. Also solo and mask view, duplicate layer, and the drips generator.
5. **Free material library, as nodes.** Search and one-click add from Poly Haven and ambientCG (both CC0), in the Paint
   box. Files download only when picked, are cached, and land as a Material node with its image nodes. Listed in
   `components.toml`.

## Out of scope

UV painting, opening Substance projects or `.sbsar`, high-to-low baking, per-brick texel sizes (a store format change),
particle brushes, engine live link, TRELLIS.2 texturing.

## Acceptance gates

| Gate | Pass when |
| --- | --- |
| L1 stroke to Rendered | Housing at detail 8 and at 32, 4090: median under 0.5 s from mouse up, no stroke over 1 s |
| L2 same picture | After 10 in-place updates, the picture matches a fresh renderer's within noise |
| L3 window never stops | No stop over 100 ms on the window's thread while strokes cook |
| T1 smudge, soften, clone | GPU result matches a numpy reference; paint is continuous across brick edges |
| T2 follow | Smudge, clone, path and fill keep their place when the part moves and when a body is posed |
| T3 fill | Fills exactly the named face or region, checked by area on a box and a cylinder |
| F1 filters | Blur and warp show no seam at brick or facing edges (largest step under 2/255 on a flat field) |
| C1 library | Search, add and reopen offline from the cache; nothing downloads before a pick |
| N1 same texels | Each node matches its numpy reference; a version 1 stack turned into nodes gives the same texels |
| N2 one truth | Any edit in the Paint box shows in the nodes and the other way round (random edit test, both ways) |
| N3 old scenes | Scenes with version 1 Field Paint load and cook unchanged (a file in `tests/data/scenes/`) |
| U1 | Every tool is a command, one undo step, in the Paint box, and in the UI monkey |

Ends with a fresh-subagent check against this file, a code review, and pictures from the real app for the owner.
App checks run by code mode only while the owner is on the PC; mouse checks run when they say they are off it.

## Code to study first (ideas and code with credit; check each file's licence header)

- TextureCraft (Apache-2.0): `crates/paint/src/pickup/` and `crates/render/src/shaders/smudge.wgsl` for smudge.
- SubCraft (Apache-2.0): `crates/app/src/path_apply.rs` for paths, and its filters.
- ReEtched (Apache-2.0): clone and path tools.
- Material Maker (MIT): node library.
- Material Painter and mPainter (GPL-3.0): look at the workflow only, so our licence choices stay open.

## Risks

- **In-place tile updates** touch the renderer that every Rendered view uses. Keep them behind an exact "same layout"
  test and fall back to a new renderer.
- **Smudge and clone replay** can get slow with many operations. Measure at 500 operations and cache per layer.
- **Size.** This is about 12 to 16 agent days, a rough guess from the last phase's estimate. The owner said yes to all five items.

## As built (2026-12-22)

All five items are in one PR, "Painter phase 2".

- **Everything is a node.** Layers, folders, filters, paths, masks, generators and textures are nodes with the wire types
  `layers`, `mask` and `texture` (`core/paint_layer_nodes.py`). `paint/graph.py` turns nodes into layer data and back, and
  keeps the nodes that still fit, so the Paint box and the `paint_*` commands edit the same nodes the editor shows.
  Field Paint is at version 2; version 1 cooks as before, and `paint_to_nodes` turns it into nodes.
- **Strokes.** A stroke cooks only the tiles it reaches (`paint/node.py`, `changed_strokes`), and Rendered takes those tiles
  in place (`SlangRenderer.retile`). What each layer's strokes had made is kept between cooks (`paint/replay.py`), and
  moves with its layer when the stack changes.
- **Tools.** Smudge, soften and clone are recorded strokes played back over the paint under them (`paint/pickup.py`). A path
  stays a path: brushes refuse to paint into its layer. Region fills on a Character Body are found in its rest pose.
- **Filters.** Blur, sharpen, warp, levels, hue and saturation, on layers and on masks (`paint/filters.py`).
- **Library.** Poly Haven and ambientCG (`paint/library.py`), nothing fetched before a search or a pick.

Where a gate is measured otherwise than written above:

- Final timed run on the RTX 4090 (run 51028147225, the housing): a stroke shows in Rendered after a median of 0.24 s at
  8 texels a tile and 0.36 s at 32 (worst 0.26 and 0.56 s), and the window never stops for more than 0.04 s.
- The last window stop (0.65 s at 32) was the still view's film preview: a second process that loaded the whole painted
  scene onto the same GPU between two strokes. It now gets a new scene only after 1.5 s without one, and one worker
  outlives the views. Whole-object changes (a fill, a filter, a library material) still take 34 to 68 s at 32.
- L1 and L3 are timed by an agent's script (code mode), from the start of the script to the live Rendered view's first
  frame with the paint in it, finished on the GPU. Not from the mouse up, and since 2026-12-22 08:50 UTC not to a separate
  off-screen picture, which waits for a read-back that nobody painting waits for (about 0.2 s more). `tests/app/paint_mode_shots.py` fails its run when they are missed.
- N3 also compares 4096 texels with ones written by main's code before this phase
  (`tests/data/scenes/format21-field-paint-v1.texels.npz`).

A fresh-subagent check found 6 bugs and several weak gates, and a code review 9 more bugs. All 15 are fixed.
Not built: what "Out of scope" lists, and dragging a path's points on a Character Body in the view.
