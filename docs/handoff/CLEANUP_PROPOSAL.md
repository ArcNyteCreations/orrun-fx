# Cleanup proposal (2026-12-21): stale files and references

Status: PROPOSAL ONLY. Nothing here is deleted by the handoff PR. The owner approves a list, then one PR does it.
Method: two read-only Sonnet research passes (code/CI and docs) on main at 09bf638 (plus PRs 586-595 as of 2026-12-21).
Not executed: no tests were run, so "stale" means "no live references found", checked by grep and by workflow use.
Git dates are useless as a staleness signal (history was squashed on 2026-12-18); judgement is by content.
Earlier cleanup: PR 583 (plan `docs/plans/repo-cleanup.md`) removed the OpenGL viewport and three splat workflows.

Superseded tech used for the search: splats as a core (import/export only), Warp/Newton for rendering (Slang
replaced it; sims still run on Warp until each moves to simkit), film v1 / splat-era film, grown-body / MRI hand /
finger gate (replaced by import-base, 2026-12-20), OpenGL viewport.

## A. Safe to delete or fix in one PR (owner approval needed)

| Item | Why | Check first |
|---|---|---|
| `viewport.vsync` pref (`app/prefs.py:149`, `prefs_names.py:77,167`, `prefs_apply.py:104`) | Vulkan viewport vsync is always on | tests that list prefs |
| `main_window._fields_need_mesh`, `field_pass_error` (~`main_window.py:6569`) | fallback for GL field shader failure | `app/vk/*` never sets `field_pass_error` |
| Dead splat-era one-offs in `packages/splatchar/scripts/` (`field_gpu_bench`, `appearance_gpu_bench`, `appearance_full_body`, `cycles_reference`, `neck_plug`, `paint_parity_demo`, `tune_flesh`, `field_spike`, `field_agent_tasks.json`) | benches of splat-as-core | `char-gpu-field` / `char-gpu-appearance` workflows run some by path: delete per file only if unreferenced |
| `experimental/orrun-render/tools/slang/{pod_grown_hand_film,fr7_grown_shots,head_check*,head_refs}.py` | grown hand and head check one-offs | `head_check*` imports `bench.c2_recipe` (goes with group B) |
| Stale wording: `slang-render.yml:1-5,27-28,69,220-222`, `renderer-tests.yml:2`, `tools/slang/README.md:3,13-14`, `SLANG_BENCH_WARP_COMPILE` | name the retired Warp renderer | check `bench.py` for leftover Warp compile timing |
| `tests.yml:127` comment "nothing in src/orrunfx imports it yet" | WRONG: src imports splatchar ~300 times | reword |
| Comments naming the GL viewport: `app/__main__.py:329-330` (PyOpenGL dlsym workaround, maybe dead code), `prefs_apply.py:104`, `view_image.py:11`, `geo_overlay.py:459`, `core/character_view.py:102`, `app/vk/{film,raster}.py` + shaders | PyOpenGL is gone | read `__main__.py` near 329 before deleting |
| `pyproject.toml:18` PySide6 `OpenGLWidgets` | may be unused | check imports |

## B. Needs a port first (stale, but still wired in)

| Item | Blocker |
|---|---|
| Grown-body bench: `character/grown_hand.py`, `grown_bench.py`, `c1_bench.py` (partly), `character/fit/*`, `character/data/fitted/nail_size_jung.json`, `tests/character/test_{grown_hand,c3_posing,c2_recipe,c1_bricks,hand_fit}.py` | `fit/gates.py:266-267` imports grown_bench/grown_hand; `c1_bench.founder` used by c1/c2 tests and `bench/c2_recipe.py`; `regions.py:57`, `skin_maps.py`, `posing.py` import from `fit` |
| MRI / ANSUR / anny data and scripts: `packages/splatchar/tools/grown_hand/**`, `tools/grown_body/build_ansur.py`, `src/splatchar/data/anny_skeleton.json`, `data/grown_body_ansur.json` | `mri/*` scripts import `grown_bench`; `character/fit/sources.py:37` cites the MRI path. DO NOT delete `zanatomy_mhr.json` / `tools/zanatomy`: MHR is kept for skeleton and weights |
| FR7 finger gate: `experimental/orrun-render/.../bench/{fr7_grown,fr7_ab,grown_hand,c2_recipe,c3_posing,relief_fit,skin_patch,look_gate}.py`, `tests/test_fr7*.py` | `fr7.py:540,630` imports `fr7_grown`; `slang-render.yml` weekly schedule (cron already OFF) and `warp-lang==1.20.1` + splatchar install for finger_grown. Keep FR7 `hero` gate (renderer, not grown) |
| `packages/splatchar/src/splatchar/grown/{hand,skin,skin_field,skeleton}.py` + `tests/test_grown_*.py` | `grown/creator.py` is used by `character/creator_commands.py` (~10 call sites): port the character creator UI to import-base first |
| splatchar retirement as a whole | ~300 imports from `src/`: `model.recipe.EXTERNALS` (Scan Skin Adjust node, sculpt), `rig.*` (37), `package`, `family`, `paint.*`, `splats`, `skinning`, `body`, `flesh.*`, `muscles`; packaging (`orrunfx.spec`, `pyproject.toml`, `release/notices.py`); workflows that install it (agent-bench, sim-kernels, ui-shots, ui-stress, node-editor-scale, tests, gpu-tests, slang-render, char-*); `gpu-image.yml` target `splatchar-gpu-runner`. Order: (1) move model/recipe, rig, paint, package into `orrunfx`; (2) drop splat-only modules (`core/splatstore.py`, `core/character_view.py` CPU splat draw, `splatchar/{splats,surfels,gpu_pose,spike,bench}.py`, `appearance/`); (3) retire `char-ci`, `char-gpu-tests`, `char-gpu-appearance`, `char-gpu-field` workflows and the Blender add-on build. Owner rule 2026-12-21: no thread works on going-away tech, so this is its own phase |
| Warp in sims (about 70 files in `src/` import warp/newton) | NOT removable yet: sims move to Slang simkit one by one (plan `orrun-fx/sims/seamless/PLAN.md`, PR "sims work together") |
| `experimental/orrun-render/tests/warp_ref.py` + `tests/data/warp_ref/*` (372 KB) | frozen pictures still referenced by `test_slang*.py` and `renderer-tests.yml`; replace with film v2-v4 references, then delete (name is a misnomer) |

## C. Keep (looks stale, is used)

`scripts/native_import_check.py` and `src/orrunfx/gates/*`, `*_gate_gpu` (run by path via `slang-render` `cmd=`);
`src/orrunfx/api.py` + `api.pyi` (code-mode API); `scripts/terrain/dem_stats.py`; `scripts/trellis2_*.py` and
`trellis2-test.yml` (import-base phase 1); experimental `tests/data/splats_v1*`, `stream_v1*`, `splatfile.py` (import/export
goldens); `bench/cycles.py`, `mitsuba.py` (references); `tests/app/test_qt_modules.py` QtOpenGL entries (Qt module lists);
`app/field_store.py` (CPU half of the old GL field); workflows `zozo-release`, `neural-cloth`, `pyro-look`, `mutation`.
Not checked: whether `src/orrunfx/render/orrun.py` still carries film v1 code.

## D. Docs

Banners only are added by this PR (see list at the end). Proposed moves to `docs/archive/` (owner decides):

| Doc | Action | Reason |
|---|---|---|
| `docs/handoff/README.md`, `TRACKS.md` | archive | already bannered Dec 13/14 history |
| `docs/handoff/notes/` (17 files; renderer-n3/n6-n9/s1/field, rig-a7*) | archive | splat/Warp-era renderer; rig notes cite deleted `app/gl_body.py`. Keep `vulkan-viewport.md` |
| `docs/plans/{data-fitted-humans,data-fitted-hand-d1,fr7-grown-finger-gate,grown-skeleton-p2,hand-relief-mottle,real-head-check}.md` | archive | wholly superseded (banner present) |
| `docs/plans/{skin-match-scan,skin-detail-scan,scan-skin-import}.md` | check, then archive or banner | chain starts at real-head-check; relation to import-base unclear |
| Merged-phase plans: `film-v2`, `film-v3`, `film-second-render-tdr`, `ai-code-mode`, `black-boxes-over-view`, `sims-gas-p0`, `motion-blur-ocio`, `native-core-in-ci`, `test-build-guide`, `ci-main-green`, `snow-reality-gate`, `scene-composition`, `rendered-no-freeze`, `handoff-trim` | archive (list only) | guesses from status lines; keep if a thread still cites them |
| `docs/PHASE1_SPEC.md` | archive | Phase 1 assumed Warp/Newton and OpenGL |
| `docs/characters/{orrun-fx-merge-plan,handoff-orrun-fx,in-orrun-fx}.md`, `docs/characters/research/*` | archive | Dec 12 InsideOut merge docs (goal done or dropped); contain OpenGL/gsplat/Warp content |
| Duplicates: `docs/characters/CLOUD_GPU.md` vs `docs/CLOUD_GPU.md`; `docs/FIELD_MODELING.md` vs `docs/characters/field-modeling.md` vs `characters/research/field-modeling.md` | merge or delete the older | the character CLOUD_GPU cites missing `char-gpu-spike.yml` |
| `docs/UPGRADE_PATH.md:10,57`, `FEATURE_PARITY.md:143,172,226`, `WORKSPACES.md:8,21,41,80,173-177`, `HAIR.md:20-22,217-226`, `NATIVE_CORE.md:3,477,508`, `PAINTER_PARITY.md:13,189`, `UNIFIED_FIELD.md:22-73` | fix lines | OpenGL "still to remove", splat workspace, Gaussian hair, Warp-only wording, splat size tables |
| `docs/characters/{anatomical-rig,flesh,family-traits,C3,FITTING,creating,research-and-roadmap}.md`, `anatomy/README.md`, `format/character-package.md` | banner | grown/anny/tissue-layer work stopped 2026-12-20; `anatomical-rig.md:691` cites deleted `app/gl_body.py` |

Sim docs that still describe Warp/Newton as current (CLOTH, DESTRUCTION, MPM, SPARSE_SOLVERS, GARMENT_PARITY,
PERFORMANCE, ARCHITECTURE, WINDOWS_APP, TESTING, ROADMAP, GATES, COMPONENTS): update as each sim moves to Slang
(repo-cleanup.md); not stale yet.

Broken path references found (fix or drop): `char-gpu-spike.yml` (CLOUD_GPU docs), `app/gl_body.py`
(anatomical-rig), `gl_film.py` (NATIVE_CORE), wrong relative paths in `characters/handoff-orrun-fx.md`,
`docs/appearance.md`, `scripts/hero_e2e.py`, `docs/USD_PACKAGE.md`, `cloth/nedo-vs-vbd/SUMMARY.md`,
`docs/plans/ai-code-mode-bench.md`, `scripts/train_lora.py`, `RUST_ROUND_BRIEF.md`. References to `judges/...`,
`orrun-fx/...`, `review/...` point at the owner's project files folder, not the repo (see START_HERE section 5).

## E. Not in the repo (project files folder, owner decides)

Film rounds `orrun-fx/characters/grown/anny/archive-film-rounds/film..film16` (archivable; keep film17 and JUDGES.md),
MRI/field PNGs under `.../anny/`, and `orrun-fx/characters/c1..d1` PR bodies for merged work.
