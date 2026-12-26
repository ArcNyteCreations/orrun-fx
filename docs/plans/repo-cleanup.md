# Repo cleanup: outdated code and stale tech references

## Goal
Stop agents and contributors from picking up bad decisions out of leftover code and docs. One audit, one PR.

## Current tech (checked against main 80518b7)
Unified field on bricks, traced directly by the Slang/Vulkan film renderer (film v2/v3). Splats import/export only, polygons export only. Lavapipe is the software fallback. Sims still run on Warp/Newton (132 kernels, 64 files) and move to Slang compute. Body direction: import a base mesh, wrap our rig; MHR only for skeleton/weights.

## Scope of this PR (owner approved all findings, 2026-12-20 16:54 PT)
- Wording fixes: README, pyproject, ARCHITECTURE language split, UPGRADE_PATH viewport row.
- **OpenGL viewport removed** (Vulkan + lavapipe is the viewport; the dots `viewport.Viewport` stays as the last fallback): deleted `app/gl_viewport, gl_film, gl_solid, gl_body, soft_gl, drag_bench`, their tests (`test_gl_viewport, test_gl_body, test_soft_gl`, GL cases in golden, matcap, viewport_quality, prefs), the `mesa-llvmpipe` component, `PyOpenGL`, and the A7 drag-gate CI step. The CPU half of `gl_field.py` (bake, pack, pick, ray_hit) lives on as `app/field_store.py` because the Vulkan viewport uses it.
- Grown-body plans, `docs/characters/grown/README.md` and `docs/handoff/STATE.md` marked superseded/stale (not deleted: history).
- Splat-renderer one-off workflows deleted: `char-gsplat-windows`, `char-gpu-spike`, `char-gpu-hero`. `packages/splatchar` stayed then; on 2026-12-26 its unused third went (98 `char_*` commands on files, the Blender splat painter, splat fitting, family commands, `char-gpu-appearance` and `char-gpu-field`), and the rest moves into `src/orrunfx`.

## Out of scope
PR 581's splat-era film renderer removal; sim code; `experimental/`.

## Findings that need no action or later work
- The `*_gate_gpu` scripts and `api.py` are NOT orphans: they run by path from `slang-render.yml` (`cmd=`) or are the code-mode API. My first scan missed `-m`/`cmd=` uses.
- Docs still describing Warp (ARCHITECTURE, PERFORMANCE, WINDOWS_APP, TESTING) change as each sim moves to Slang; not stale yet.
- (Done 2026-12-25.) `viewport.vsync` preference had no effect on Vulkan (vsync is always on): remove the pref in a follow-up that touches preferences.
- Still-GL wording in UI_DESIGN, WORKSPACES, NODE_GRAPH, FEATURE_PARITY, PHASE1_SPEC: historical notes; PHASE1_SPEC should be archived.

## Acceptance
Wording changes read true against main; no code behaviour changes; `pytest tests/components` still passes; findings 1-5 each get an owner decision.
