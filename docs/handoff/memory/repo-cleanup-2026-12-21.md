---
name: repo-cleanup-2026-12-21
description: What the stale-tech cleanup removed and what remains
---
Status: merged (PR 583, 2026-12-21; owner "Approved for all")
- Removed: OpenGL viewport (`app/gl_viewport`, `gl_film`, `gl_solid`, `gl_body`, `soft_gl`, `drag_bench`), PyOpenGL, mesa-llvmpipe component, workflows char-gsplat-windows / char-gpu-spike / char-gpu-hero. CPU half of `gl_field` is now `app/field_store.py`. Last viewport fallback = dots view.
- Marked SUPERSEDED (kept as history): grown-body plans in `docs/plans`, `docs/characters/grown`, handoff STATE.md.
- NOT orphans (do not delete): `*_gate_gpu` scripts (run by path via slang-render `cmd=`), `api.py`. An import scan misses these.
- Left: dead `viewport.vsync` pref; Warp docs (ARCHITECTURE, PERFORMANCE, WINDOWS_APP, TESTING) to update as sims leave Warp; PHASE1_SPEC to archive; stale comments naming the GL viewport in `app/vk/*`.
- `packages/splatchar` still in tree (slated to retire; owner: no thread works on going-away tech). Before removing: port Scan Skin Adjust node (`splatchar.model.recipe.EXTERNALS`) and slang-render.yml's install of it. `skin_optics` already moved to `orrunfx.character.skin_optics`.
- Lesson: ruff caught a truncated function from a scripted file split; diff function ASTs against the original after any split.
