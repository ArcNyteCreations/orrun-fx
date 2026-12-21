---
name: surface-textures-app
description: Read for textured imports (Field Import node), tiles/NTC in Rendered
---
Status: merged (PRs 477, 482, 488; 2026-12-16)
- Finding: app fields had no surface tiles; only glTF imports and character skin stores do. Added Field Import node (core/import_nodes.py; glTF/GLB or brick-store folder; cached via ORRUNFX_IMPORT_CACHE_DIR; File > Import Textured Prop), Rendered draws source-store tiles, prefs viewport.textures (auto/full/neural) and texture_budget.
- NTC bake runs in a SUBPROCESS (`python -m orrunfx.app --ntcbake`): SlangPy holds the GIL while waiting on GPU.
- Gates (4090): full 4.15 / neural 5.36 ms/frame 1080p; neural vs full 50.0 dB frame, 39.3 dB zoom.
- Open meshes (helmet, 18 open loops) gave phantom sheets in shape-only view; chose SHELL treatment (|d| - 1.25 bake cells; sdf_native.BAKE_CELL): 0% phantom. Winding number rejected (drops layered pieces).
- Open follow-ups: tiles through cuts/blends and in Lit raster; import store coarse levels still pseudonormal. Booleans on textured imports fall back to display colour.
- Runner note: service runner obelisk cannot open app windows; use desktop runner obelisk-2.
