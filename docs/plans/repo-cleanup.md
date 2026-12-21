# Repo cleanup: outdated code and stale tech references

## Goal
Stop agents and contributors from picking up bad decisions out of leftover code and docs. One audit, one PR.

## Current tech (checked against main 80518b7)
Unified field on bricks, traced directly by the Slang/Vulkan film renderer (film v2/v3). Splats import/export only, polygons export only. Lavapipe is the software fallback. Sims still run on Warp/Newton (132 kernels, 64 files) and move to Slang compute. Body direction: import a base mesh, wrap our rig; MHR only for skeleton/weights.

## Scope of this PR
Safe wording fixes only: README, pyproject description and workspace comment, ARCHITECTURE language split, UPGRADE_PATH viewport row. Everything below that removes or rewrites behaviour is listed for a decision, not done.

## Out of scope
The splat-era film renderer (PR 581 removes it; do this audit's follow-ups on main after it merges). Sim code, `experimental/`, `packages/splatchar` (reference twins until their gates pass).

## Findings, needing a decision (not changed here)
1. **OpenGL viewport still ships as fallback**: `app/gl_viewport.py` (1768 lines), `gl_film`, `gl_field`, `gl_solid`, `gl_body`, `soft_gl`, plus `PyOpenGL` dependency and the "Mesa llvmpipe" component. `make_viewport` falls back to GL when Vulkan is unavailable, but lavapipe is now bundled, so GL is probably removable (~3.9k lines, one dependency, one component). Docs UI_DESIGN, WORKSPACES, FIELD_MODELING, NODE_GRAPH still describe GL files. Needs owner OK; remove in one PR with docs.
2. **Docs that describe replaced tech**: ARCHITECTURE (Warp graph replay, "Data stays on the GPU in Warp arrays"), PERFORMANCE, WINDOWS_APP (self-test "checks Warp", app ships Warp/Newton), TESTING (Warp kernel cache), LOOK/RENDERING (Cycles as reference renderer, still true in CI), PHASE1_SPEC open question about OpenGL. Rewrite as each sim moves off Warp; archive PHASE1_SPEC.
3. **Stale handoff state**: `docs/handoff/STATE.md` is dated 2026-12-18 and still lists motion blur, scene composition and the finger gate as the critical path; the grown-body plans (`docs/plans/grown-skeleton-p2.md`, `fr7-grown-finger-gate.md`, `hand-relief-mottle.md`, `data-fitted-*`) and `docs/characters/*` describe the stopped tissue/fat/MHR-identity direction. Mark as superseded or archive after confirming with the owner.
4. **Splat-era character workflows**: `char-gsplat-windows.yml`, `char-gpu-spike.yml`, `char-gpu-hero.yml`, `char-gpu-appearance/field.yml` target the splat renderer path; `packages/splatchar` has 42 Warp kernels. Candidates to retire with the body-direction change.
5. **Orphan modules** (no importer, found by AST scan): `app/liquid_shot_gpu`, `gas/index_gate_gpu`, `gas/flow_map_gate_gpu`, `gas/plume_gate_gpu`, `flip/gate_gpu`, `mpm/bench_gpu`, `simkit/gate_gpu` (likely run by path from workflows; check before deleting) and `api.py` (stub next to `api.pyi`). Everything else in `src/orrunfx` (489 modules) is imported.
6. **Non-sim Warp** still in: `unified/baseline.py`, `core/{gpu_kernels,memguard,determinism,snapshot,chunks,checkpoint,liveflesh}`, `fields/collider.py`, `character/posing.py`, `app/{prefs,mpm_shot_gpu}`. Belongs to the sims-off-warp phases; not stale yet.
7. TODO/FIXME markers: only two in the whole repo, nothing to act on.

## Acceptance
Wording changes read true against main; no code behaviour changes; `pytest tests/components` still passes; findings 1-5 each get an owner decision.
