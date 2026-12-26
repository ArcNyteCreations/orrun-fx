# Paint feature checklist: Substance 3D Painter, with Blender as the floor (fields era)

This maps what Substance 3D Painter does to **Paint**, Orrun FX's texture painter, as built on unified fields
(updated 2026-12-22 with painter phase 2, `docs/plans/painter-2.md`). Paint has no product name of its own:
it is Paint mode on the Stage (the Paint verb, the mode row's Paint, the glass Paint box) and the `paint_*`
commands. It was written from Substance 3D Painter's **public user guide and release notes only** (links at the
end) and the public Blender docs. Every feature is our own code, UI and presets; nothing needs a Substance licence.

The earlier version of this file planned for polygon meshes and splats (`TexelScene`, `PaintScene`). Splats are now
import and export only, and models are fields, so this version lists what Paint does on fields. The splatchar
paint engine still paints character packages; the field painter shares its layer model, masks and smart materials.

Marks: **Built** (in the code, with a test), **Better** (beyond Substance, and how), **Later** (planned, not built),
**Skip** (not taken, with why).

**The rule that makes parity cheap.** A field has no UVs. Every level-0 tile texel of every brick facing is a paint
sample with a position, a normal and a footprint, so every layer, mask, generator and brush is a function of 3D
position evaluated on the GPU (`paint.slang`), matched by a numpy reference in the tests. UVs appear only at
export, where the field is remeshed and baked.

**Where we start ahead.**

- No UVs, no seams, no texel stretching while painting; the same stack paints a sculpt, an import or a body.
- Paint follows edits and poses: strokes are anchored to the part under them (moved, turned or resized in Edit
  mode, the paint goes with it) and to a Character Body's rest frames (posed, it stays on the skin).
- Generators read the field's own SDF bakes, so wear and dirt follow every sculpt with no bake step.
- Every action is a command (one undo step), so an agent paints with the same tools as a person. AI texturing is
  an opt-in plug-in that writes ordinary editable layers; it is never required and never downloads by itself.

---

## 1. Layers

| Substance feature | Paint on fields |
| --- | --- |
| Paint layers | **Built**: `kind: "paint"` layers hold recorded strokes (dabs, channels, tip, mirror), rasterised per texel each cook (`paint/strokes.py`), so they survive detail changes and edits |
| Fill layers | **Built**: per-channel sources: constant, noise, grooves (machined marks), projection, triplanar / planar / cylindrical images, text |
| Folders with their own masks | **Built**: `kind: "folder"`, up to 4 deep; the children composite, then the folder blends by its opacity x its masks (shader ops 6/7) |
| Blend modes per channel, opacity | **Built**: normal, multiply, add, subtract, screen, overlay, detail per channel; layer and folder opacity |
| Everything as nodes | **Better**: every layer, folder, mask, generator, texture and filter is a node wired into Field Paint; the Paint box and the `paint_*` commands edit those nodes (`paint/graph.py`). `paint_to_nodes` turns an older scene's layers into nodes with the same look |
| Duplicate layer | **Built**: `paint_duplicate_layer` |
| Filter layers | **Built**: blur, sharpen, warp, levels, hue on everything below, kept editable (`paint/filters.py`) |
| Instance layers, anchor points | In part: one mask or texture node can feed several layers. **Later**: a layer read by layers above it |
| Undo | **Built**: every paint command is one step of the app's undo stack |
| Layer thumbnails, solo | **Built** in part: each row in the Paint box says its name, kind, opacity, strokes and shows a colour chip; `paint_show` shows one layer alone or its mask, with a way back always in the box |

## 2. Masks and generators

| Substance feature | Paint on fields |
| --- | --- |
| Curvature, AO, cavity, thickness, position, world normal | **Built**: from the SDF bakes (`ps_bakes`), plus height, facing, region, noise, feature (named faces, edges, corners, parts), projection and strokes masks |
| Generators with settings (dirt, edge wear, dust, ...) | **Built**: `generator` masks with settings kept editable: edge_wear, dirt, dust, cavity_grime, drips, position, world_normal, id, thickness (`paint/generators.py`) |
| Smart masks | **Built**: `paint_save_smart(mask_of=...)` saves a mask stack to the shelf |
| Levels | **Built**: lo, hi, contrast, invert, opacity and combine ops (multiply, add, subtract, max, min, replace) on every mask |
| Filters (blur, warp, sharpen, HSL, slope blur) | **Built**: blur, sharpen, warp and levels on a mask, those and hue on layers. **Later**: slope blur |
| ID mask | **Built**: the `id` generator and feature masks use Edit mode's names |

## 3. Smart materials and libraries

| Substance feature | Paint on fields |
| --- | --- |
| Smart materials | **Built**: 20 built-ins (splatchar's 10 plus gold, copper patina, chrome, painted plastic, rubber, leather, varnished wood, concrete, chipped paint, glazed ceramic) |
| User shelf | **Built**: `paint_save_smart` writes JSON to `~/.orrunfx/paint/shelf` (`ORRUNFX_PAINT_SHELF`); the Add menu lists them |
| Import PBR texture sets (ambientCG, Poly Haven) | **Built**: `paint_material_folder` reads a folder of maps (colour, roughness, metal, normal, height) as a triplanar fill |
| Asset library | **Built**: search Poly Haven and ambientCG (CC0) and add a material in one step (`paint_library_search`, `paint_library_add`, Add > Free Materials, which opens the [Library](LIBRARY.md)); each lands as a fill layer node with an image node a map. Downloaded only when added, then kept |
| .sbsar, Substance Source | **Skip** (paid, closed formats) |

## 4. Brushes and tools

| Substance feature | Paint on fields |
| --- | --- |
| Brush size, flow, hardness, spacing | **Built**; F sets the radius on the view |
| Tips (alphas) | **Built**: round, square, spatter, grain, chalk (procedural, seeded) |
| Pen pressure | **Built**: to radius, flow or both |
| Eraser | **Built**: E; erases a paint layer's channels along a stroke |
| Symmetry | **Built**: mirror across X, Y, Z (any combination) through the object's centre |
| Colour picker | **Built**: I picks the painted colour under the cursor |
| Projection / stencil, decals | **Built**: `paint_project_image` (SDF visibility); AI views project the same way |
| Text tool | **Built**: `paint_text` (a planar text decal, kept editable) |
| Smudge, soften, clone | **Built**: `paint_stroke(brush=...)`; replayed on the paint below, so they stay editable |
| Polygon fill | **Built** as region fill: a face, a smooth region or a whole piece under a click, or a named face or part (`paint_fill_region`) |
| Paths | **Built**: `paint_path` stays a path: drag its points, change its brush. Wide spacing gives rivets and stitches. **Later**: ribbons |
| Lazy mouse, straight lines | **Built**: Steady (the brush trails the cursor), Shift-click |
| Radial symmetry | **Built**: up to 64 copies round an axis |
| Particle brushes | **Later** (physics-driven weathering from our own solvers) |

## 5. Projections for fills

| Substance feature | Paint on fields |
| --- | --- |
| Triplanar | **Built**: scale, sharpness, offset |
| Planar, cylindrical | **Built** (planar decals land on the side facing them only) |
| UV projection | **Skip** while painting (fields have no UVs); UVs exist at export |
| Warp projection | **Later** |

## 6. Bakers

| Substance feature | Paint on fields |
| --- | --- |
| Curvature, AO, cavity, thickness, position, world normal | **Built** from the field's SDF, re-made each cook (no bake step) |
| High-to-low normal, height and colour transfer | **Later** |

## 7. Channels

| Substance feature | Paint on fields |
| --- | --- |
| Base colour, roughness, metallic, normal | **Built** (albedo linear ACEScg; tiles BC7 / BC5) |
| Specular, anisotropy (tangent) | **Built** (`aniso` f16 tiles) |
| Emissive | **Built**: `emission` (f16 tiles, linear, any brightness) |
| Height | **Built**: `height` in mm (in the `openpbr_mask` tile) |
| Opacity | **Built**: `opacity` (OpenPBR geometry opacity) |
| Coat | **Built**: `coat` weight |
| Texel density | **Built**: per object detail 8 / 16 / 32 texels a tile side, or auto from the finest stroke (16M texel budget). **Later**: per-brick sizes (a store format change) |

## 8. Viewport and display

| Substance feature | Paint on fields |
| --- | --- |
| Live 3D viewport | **Built**: Paint mode on the Stage; the brush ring, the mirror ring and the stroke's wet paint show while drawing, the tiles re-cook on release; Solid, Lit and Rendered all draw the paint (Solid its colour only) |
| 2D UV view | **Skip** while painting (no UVs) |
| Path-traced look | **Built**: Rendered view and film mode read the painted tiles |

## 9. Export

| Substance feature | Paint on fields |
| --- | --- |
| Export presets | **Built**: glTF, USD (+ MaterialX OpenPBR), Unreal (BC, ORM, DirectX normal), Unity (Albedo, MetallicSmoothness), Blender (one map per Principled input) |
| EXR, bit depth | **Built**: linear maps as half-float EXR; height as 16-bit PNG or EXR |
| UDIM | **Built**: k x k tiles named 1001+, OBJ and USD UVs across them (glTF refused: no UDIM) |
| Padding | **Built** (the bake's dilation) |
| Send to another app | **Later** (USD export is the bridge today) |

## 10. Automation and AI

| Substance feature | Paint on fields |
| --- | --- |
| Python API | **Built**: 32 `paint_*` commands, typed in `api.pyi`; `paint_describe` reads a stack as text for an agent |
| Batch | **Built**: any script or agent can apply smart materials over many objects |
| AI texturing | **Better**, opt-in tiers: (1) code mode, an agent (Claude or a local LLM) writes layers; (2) an image-model adapter (`paint/ai.py`) sends depth and normal views to a ComfyUI server, an HTTP endpoint with the person's own key, or the local model, and projects the pictures back as one editable folder (`meta.made_by = "ai"` with its recipe); a service on another machine needs the person's consent tick; (3) the optional component `paint-ai-sdxl` (SDXL + depth ControlNet, about 13 GB, licence accepted in setup). Nothing downloads unless the person asks |

## What Blender has (the floor) and where Paint stands

| Blender texture paint | Paint on fields |
| --- | --- |
| Draw, soften, smear, clone, fill, mask brushes | **Built**: draw, erase, soften, smudge (smear), clone, fill, masks |
| Brush falloff, strength, spacing, pressure | **Built** |
| Symmetry X/Y/Z | **Built** |
| Stencil and image projection | **Built** |
| Paint slots (one image per slot) | **Better**: a real layer stack with folders, masks and generators |
| Cavity and view-normal automasking | **Built** as masks and generators (cavity, facing) |
| Bake (Cycles) | Our own bakers cover the maps; lighting bakes stay in Blender |
| Vertex and attribute paint | **Later** |

---

## Sources

- Substance 3D Painter user guide: <https://helpx.adobe.com/substance-3d-painter/home.html>
- Substance 3D Painter release notes, version 11.1 (Nov 2025): <https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/release-notes/version-11-1>
- Substance 3D Painter release notes, version 11.0: <https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/release-notes/version-11-0>
- Substance 3D Painter, all changes: <https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/release-notes/all-changes>
- Blender manual, texture paint: <https://docs.blender.org/manual/en/latest/sculpt_paint/texture_paint/index.html>
- Blender 5.3 sculpt, paint, texture release notes: <https://developer.blender.org/docs/release_notes/5.3/sculpt/>
- Material Maker (MIT, ideas for procedural fills and generators): <https://github.com/RodZill4/material-maker>
