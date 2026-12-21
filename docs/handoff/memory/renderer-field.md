---
name: renderer-field
description: Read for renderer field phases FR0-FR9, brick contract and decisions
---
Status: merged (FR0-FR4, FR6, FR8, FR9 merged; FR5 Warp viewport closed unmerged and replaced by Slang)
- Owner bar (2026-12-14): renderer is both real-time (1080p30 on 4090) and film quality, replacing Cycles; "the very best"; pick the more accurate option by default. Splats are import/export only (no splat viewport fallback).
- Brick contract: stream/1 "bricks" folder; per level L{l}.coord/key (Morton)/sdf.u8 (n,512), band=4 cells, tiles r x r with BC blocks, facing masks; resolve() flattens edit layers; multi-mesh prop = several stores + identity instances. Edge data in each brick (owner choice) for sharp edges.
- Decisions: hard facing pick; tiles filtered in sRGB; hero skin = f16 tiles (BC6H fails dE<0.5), bc6h for LOD stores; hero-instance blending (bricks VERSION 2); strands = round-cone pieces, Huang BSDF, splat hair removed (export_hair_splats deprecated, removal in 0.3.0); posed bodies via shell maps (2 mm layers, 1 Loop step).
- Gotchas: FR2 "weave" was bad mesh-import distance (fixed with exact mesh distance); Warp NVRTC compile blowups (>15 min) from huge kernels, fix inline=False; this history is why Warp was retired from rendering.
- Judge round: asks included cubic magnification, Cycles reference FLIP per region, denoiser + firefly clamp (clamp_indirect=10), filmic curve (AgX).
- Docs: docs/handoff/notes/renderer-field.md has per-phase numbers.
