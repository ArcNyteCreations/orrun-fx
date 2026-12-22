# Archive of merged work (lessons only)

Merged work no longer steers the project; the lessons are kept. Detail is in `git log`, PR bodies and
`docs/plans/<name>.md`. Updated 2026-12-21 (added the Dec 18-21 block first; the older block is the 2026-12-18 archive).

## Merged 2026-12-18 to 2026-12-21 (PRs 560-593)

- **Film renderer v2-v4 (576, 578, 589; 570 TDR cap):** film mode 5-20x faster, render settings like Cycles; fair
  speed gate ends at about Cycles parity (1.08x/1.17x/0.98x head/hand/body). Lessons: the old gate counted ~29 ms
  fixed cost against film only; GPU runs stuck in a low power state under short Vulkan submits swing 10x; skin code
  compiled only where used; long dispatches trip the Windows TDR (slice them). Speed work closed by the owner.
- **Splat-era film removal and repo cleanup (581, 583):** OpenGL viewport, PyOpenGL, mesa-llvmpipe component and three
  splat workflows removed. Lesson: an import scan misses by-path scripts (`*_gate_gpu`, `api.py`); diff function ASTs
  after any scripted file split. Left for later: see CLEANUP_PROPOSAL.md.
- **Characters (560, 577, 585):** scan import as field maps; TRELLIS.2 body test (test only; texturing mode only in plan);
  import with our skin detail (multi-part, normal-map switch, procedural pores baked). Decision: import-base replaces
  grown bodies; grafts paused.
- **Lighting (587):** Blender lights, 32 presets, physical sky, sweep, fog, god rays (stage beams slightly faint).
- **Sims (566, 512, 584, 586, 593):** FLIP on simkit; smoke flow maps (opt-in); cloth solver picked per contact group;
  unified Slang cloth solver with rigid parts and two-way water/air coupling (ZOZO gap was matched physics: ZOZO holds
  gravity off for sew_time and has no damping; gate = mean distance vs nudged-ZOZO floor); Heat Map view.
- **UI / world / modeling (579, 590, 592):** Stage with benches (pinned benches, obsidian glass, edit box x-ray, dope
  sheet); terrain generator T0-T3b; modeling build (sculpt brushes and masks, seams, deforms, filters, curves, welds,
  UV/retopo). Windows CI wide-font gotcha: judge "room came back" on full-word width.
- **CI (569, 571, 573, 574):** 4090 suite runner-guard fix, lavapipe for ui-stress, flaky quarantine, weekly FR7 run off.

# Archive of merged work, 2026-12-18 version

## Gamma UI build (phases 1-7)
- Shipped: glass look (theme.py tokens, glass.py), StageChrome L bars, edit boxes, drawers, Dark/Light/System, view modes Wire/Solid/X-ray/Heatmap/Color/Debug/Lit. Latched = grey #3A444C + amber square #FF9F2E; cyan = live data only; warning #FFD23F.
- Settled, don't reopen: the two L bars are fixed; sideways leg labels stay; icon legs under 1400 px fine; Light = pale blue glass on mid-grey stage; Lens opens only on request.
- Gotchas: run each MainWindow test in its own pytest process; resize after show(); new files need 0 ty diagnostics; Windows lacks the fonts; show owner 2x shots; GL in container = Xvfb + QT_QPA_PLATFORM=xcb.

## Solid view cuts
- Traced Solid drew cuts as uncut: march accepted |f| < 1 px but cutters reach 1e-4*size past the face. Fix: hit = sign change (bisect). Not a driver bug.

## Deep review 2026-12-13
- Shipped: ranked backlog (docs/handoff/BACKLOG.md), Rust core guards, copy-on-write graph edits (write only via Graph methods/edit_node), atomic writes, flux-form gas advection (scene format 6), USD export.
- Keep Python/Qt/Warp; port only measured kernels to Rust.
- Owner declined, never raise: secrets in a GitHub Environment, approval for outside-collaborator workflows, moving runners off the owner's account.
- Gotchas: hold the Usd.Stage in a variable; ty baseline can go stale on merge races.

## UI design round
- Outcome: Gamma look (frameless cut glass, mirrored L view modes, info on the selected object). Light/dark is a user setting, never scene-driven. Owner wants decision cards, not prose choices, and a fresh thread per build phase.

## PR flow metrics
- Median PR open to merge 44 min; waste was CHANGES.md conflicts (fixed by PR 372) and cancelled/main-merge CI runs. CI is free (public repo).
- Merge captain rejected (slower, batches fail). Re-measure before changing batching.

## Slang / Vulkan RT measurement
- 4090 vs Warp: ray query 4-5x bricks, 6-7x instances, 25-29x hair. Slang CUDA/OptiX never made a device; D3D12 surface failed. Use strands.round_cone_hit, not hair.capsule_hit (float32 phantom hits).
- Decided: port FR1 core to Slang/Vulkan first; viewport and renderer wait. Fallback = Mesa lavapipe (bundle ICD json, never vulkan-1.dll).

## Shipped GPU kernels
- Shipped: UiResults (any app module starting a thread/pool must mention it) and precompiled sim kernels (gpu_kernels.py, nightly sim-kernels.yml). Render AOT parked.
- Warp AOT needs no GPU; set cuda_output="cubin" when all archs ship. Unchecked: nightly size/time.

## Green main
- Monkey failures were app bugs. Gas exceeding max_steps needs a node version (#366). #365 may ship as a named known limitation.
- CUDA float atomics make contact results vary; Warp CPU is deterministic.

## Org move and merge queue
- Repo is ArcNyteCreations/orrun-fx; queue is a branch ruleset (squash). Queue Windows runs use windows-latest. Old-name sessions lose the GitHub API.

## Modeling M2 poly cage
- Pivot: field edits and knife are default; cage only via Convert to Cage (Alt+E 3). Cages are not GPU-traceable.
- Gotchas: do bevels before insets/bridges; live SPH child restarts per edit hang monkey runs.

## Modeling M3 sculpt
- Strokes stored, replayed on the body at rest; correctives use a driver joint. Open: 60 fps 2M-brick gate awaits brick viewport.
- Gotchas: set_node_param takes name=; EXTERNALS register() must setdefault; use QTimer.singleShot(ms, obj, fn).

## Field modeling F6 quads
- Shipped Field Quad Remesh (unified/quadmesh.py), gates pass. Next: F6b regularity.
- Don't retry Instant Meshes (loses sharp edges) or QuadriFlow (fails bracket/knob).


---
<!-- memory/characters-bricks.md -->
---
name: characters-bricks
description: Photoreal humans on bricks plan C0-C6; what merged, decisions, formats, current direction
---
- Owner bar: finger macro (2 cm frame) with vellus hair visible. No temporary tech; splats are import/export only. Plan: docs/characters/ (C2.md, C3.md).
- Merged: C0 (PR 307), C1 hero stores (PR 403), C2 detail recipe (PR 430). C3 shell posing lives inside PR 453 (grown bodies), never its own PR.
- Decisions: melanin stored, Lab derived; hero stores 0.25 mm (hands, face) are separate instances; skin tiles skin_epi=(melanin, eumelanin, epidermis_mm), skin_derm=(blood, oxygenation, scatter); BC6H fails dE 0.5 at nail folds so hero stores use f16 r=8, body bc6h; skin_surface=(sebum, sweat, dryness) BC7. Nail beds carved into the hand SDF. Recipe texels set exactly at the texel's surface point; new traits appended LAST in species.py.
- Reference photos: use the 3 Wikimedia Commons images (list in characters/reference-photos.md), NOT the owner's phone photos. MicroGlam is NC-only (don't use).
- Direction change: MHR body mesh = temp tech; skin must come from grown anatomy (hybrid: anatomy drives macro shape/pose, skin stays an own sliding layer). See grown-bodies.md.
- Lessons: show whole-object labelled views to the owner, not only macro close-ups; gates need a shape check vs real proportions. Fist full-res tight failed with LBS/flesh (fingers sank 9 mm).
- Gotchas: bench moved to orrunrender.bench.c2_recipe (core must not import renderer); standalone hero store has bricks outside cover with no tiles; c3_bench (~7 min CPU) is the posing gate.
- Next: C4-C6 are rc.1 blockers (PRE_RELEASE 2.7); PR 453 first.


---
<!-- memory/ci-supply-chain.md -->
---
name: ci-supply-chain
description: Rules for workflows, deps, Rust core CI and static checks; read before adding Actions or deps
---
- All `uses:` are SHA-pinned. After adding one run `python packaging/ci/pin_actions.py` (the Linux 3.13 job fails otherwise); it resolves tags with `git ls-remote`.
- CI pip installs are constrained to uv.lock via `.github/actions/lock-constraints` (PIP_CONSTRAINT). Run `uv lock` after dependency edits.
- Required check "ubuntu-latest / Python 3.13" also runs ruff (F,E9,B) and a ty 1.4 per-file ratchet (packaging/ci/ty-baseline.json, ~3414). Don't re-baseline from a venv with orrunfx_core installed (counts shift by 1). New files need 0 ty diagnostics.
- Rust pinned 1.100.1 (native/orrunfx-core/rust-toolchain.toml; tests/cloud/test_rust_toolchain.py checks workflow inputs); fuzz uses nightly-2026-12-13. The `rust` job runs only when native/ or tests.yml change and is not required.
- Owed: a `CacheReader::read` fuzz target (B10 reader allocation caps).
- Session gotcha: force-push is blocked by auto mode; after a squash merge use a fresh `claude/<topic>-<ts>` branch.


---
<!-- memory/ci-tiers.md -->
---
name: ci-tiers
description: How PR/queue/main CI is tiered, generated CHANGES.md, release gate, decisions; read before touching tests.yml
---
- PR quick tier: not slow/serial, no coverage; tests >8 s call or modules with >8 s fixture are left to main (orrunfx.cloud.pr_tier, durations cached from main's Linux 3.13 run; tests/orrunfx_tier.py). Audio + compiled core are Linux-only on PRs. Required check names: ubuntu/windows 3.13, ZOZO, Blender, installer.
- Sharding: PR 4 parts, merge queue 6 (default 4 after PR 429), main 1 (ORRUNFX_SHARD). tests.yml has NO push trigger: queue + nightly cover main; nightly writes durations/impact maps; release `full_runs --dispatch` runs tests on the tag. Dependabot actions PRs: 1 part, tests/cloud only. Hosted job cap was ~10 (Team plan says 60): GitHub-side issue.
- Release gate: orrunfx.cloud.full_runs check (tests, gpu-tests, ui-stress on the exact commit).
- CHANGES.md is generated (orrunfx.cloud.changes_log, "Changes log" issue); decisions = one file each in docs/handoff/decisions/YYYY-MM-DD-name.md; old rows in CHANGES_BEFORE_2026-12-14.md.
- Nightly look checks (pyro-look, pod-crash-gate) post stills to "Look check: <name>" issues (label look-judge); a judge round must read them before rc.1. Markers gpu_repeat and look_still.
- Owner rules: runs no tests by hand; prefers landing fast and fixing forward on main's full run.
- Gotchas: pod images ghcr.io/arcnytecreations/{orrun-fx,splatchar}-gpu-runner (org packages must be public); GH_RUNNER_PAT got 403 on the new org (runner pick falls back to hosted); slang-render installs libnvidia-gl when a RunPod host lacks graphics libs.
- See speed-vs-testing-round, pr-shepherd.


---
<!-- memory/cloth-nedo-vs-vbd.md -->
---
name: cloth-nedo-vs-vbd
description: NeDO learned cloth solver as fast preview tier next to VBD; shipped; findings and limits
---
- Status: merged (PRs 457, 458). NeDO = preview backend for soft garments, VBD stays the fallback, ZOZO stays hero. Code: solvers/cloth_nedo.py (NedoClothSolver = VBD + NeDO step) and nedo_worker.py (subprocess in the `nedo` python-tool component env, so the app has no torch). "auto" picks NeDO only when Engine.preview and fast + CUDA + installed + scene_refusal None. Soft limits: stretch<=3e4, bend<=1e-4, mix<=10x.
- Measured (pod): NeDO 8-15x faster per frame than VBD (tunic 55 vs 848 ms; hood 74 vs 887 ms), 0 layer/self intersections vs VBD 223-436. All 12 GPU gates (-m nedo, PRs need labels gpu+nedo) pass on pod.
- Limits: trained at mu~10-20 N/m (our cotton ~1900, leather far higher); one material per model; not deterministic (tunic differs ~40 mm between runs); elastica test: neither NeDO nor VBD passes. Adapter refuses rigid hardware, drags/timed pins, springy attachments, laced seams, snaps. Sewing stays on VBD, NeDO takes over after sew_time.
- Pinned zhojyu/nedo 7fdfb8c (weights in repo). Needs Triton.
- Open: triton-windows on Obelisk untested; if the first gpu-tests run there fails, set the nedo component platforms = ["linux"]. Optional retrain on our stiffness.
- Future: one cloth solver (VBD+OGC) per roadmap round; VBD port to Slang (sims-off-warp).


---
<!-- memory/crash-safety.md -->
---
name: crash-safety
description: Crash-safety phase (PRE_RELEASE 2.2): defaults, merged work, remaining kill test and gaps
---
- Status: merged (PR 363). Remaining: the 4090 kill test is a hand run for the owner (docs/handoff/KILL_TEST.md), NOT done; owner runs no tests by hand, so an automated version is wanted.
- B15: ORRUNFX_SIM_PROCESS defaults ON (0 = in-process). UI reads SimWorker.sim_frame; Engine.sim_elsewhere for drag/pinch; crash toast + log in the app log folder; recovery.adopt_cache moves the bake cache to the new session.
- B16: app/geo_jobs.py (geometry thread, newest wins). B17: autosave thread when the last copy >512 KB (AUTOSAVE_SYNC_BYTES); a time-based switch failed on Windows (fsync >20 ms even for small scenes). B19: ORRUNFX_VIEW_POINTS cap, gathered on device.
- Tests: tests/app/conftest.py keeps in-process + ORRUNFX_UI_GEO_SYNC=1 unless a module is marked shipped_defaults; UI monkey runs shipped defaults.
- Fuzz at release settings: Rust readers clean (8M runs); hostile files found a gas_domains:true crash (fixed); slow cloth/sim/command fuzz left to nightly.
- Known gap: contact_sheet, scene_image of a running sim, gas exports and bake_hair_hull still build an in-app sim.


---
<!-- memory/edge-cells.md -->
---
name: edge-cells
description: find_edges pass 3 (borrowed planes) and the changed meaning of an edge record; merged PR 449
---
- Done (PR 449 merged): cells where an edge leaves a sliver of one face got no fit and read trilinear (notches). Fix = find_edges pass 3 `_borrow_planes` (Rust borrow_planes, same bits): neighbours of edge cells borrow moved planes where the crease runs through (crease_through, margin 0.03) or where planes read better than trilinear. Pass 2 uses a clean sample per plane; "better" also off-surface (3^3 grid).
- SEMANTICS CHANGE: an edge record now means "read this cell by its planes"; it can be a face cell beside a crease. Topology readers (views DC, quadmesh, GL Wire) must filter with bricks.crease_through(planes, CREASE_SLACK=0.25).
- Gate: tests/unified/test_edge_coverage.py (knife rim 59/70, 60/76 -> 70/70, 76/76).
- Cost: hard 512 edge bytes 6.4 -> 16.9 B/brick, build 2.0 -> 3.4 s; golden store regenerated (664 -> 1453 edge cells).
- Format limit, don't retry: a saddle corner with 2 convex rims + a concave wall can't be 3 planes with one max/min; stays trilinear.


---
<!-- memory/film-hair-shells.md -->
---
name: film-hair-shells
description: Strands (FR8) and posed-body shells (FR9) in FilmRenderer; design, gotchas, state
---
- Status: MERGED. FilmRenderer now renders strands and shells; FR7 finger gate uses film automatically. Thread done.
- Pick: keep Huang 2022 near-field microfacet hair, round fibres. Later option: EGSR 2025 hair LOD for whole heads.
- Oracle: frozen fr8_*/fr9_* pictures in tests/data/warp_ref (from old Warp render.py). Lavapipe matches (posed finger max 3e-7).
- Design: scene.slang scene_query does shells (shell_trace, one call site) then strands; link-time `extern static const bool SCENE_HAIR/SCENE_SHELLS = false`, FilmRenderer.scene_constants exports true. FEAT_HAIR define in film.slang; hair_eval runs AFTER the shadow ray (Warp stream order). LAMP_MASK is 0x08 (0x02 = MASK_SHELL).
- Defaults: strands.vellus melanin 0.03 (0.12 looked too dark vs skin); slang_scenes.vellus_macro pins 0.12 so frozen fr8_vellus still matches.
- Not in scope: strands riding a shell (Warp never had it). App Rendered view (FR1 core) carries no strands/shells at all.
- Shots: dispatch slang-render ref main cmd=experimental/orrun-render/tools/slang/film_hair_shots.py checkout_ref=<full sha> gpu=any; artifact slang-out/.
- Next (no thread): hair/shells in the real-time core if wanted.
- Process: GPU PRs need the `gpu` label; owner keeps GPU use minimal (one batched run).


---
<!-- memory/film-hdri-dof.md -->
---
name: film-hdri-dof
description: Film HDRI world light, thin-lens depth of field, two-lobe skin specular; MERGED
---
- Status: MERGED; nothing open. Core (real-time) has no HDRI yet.
- Design: scene.EnvMap + Scene.set_env_map; orrunrender/envmap.py (.hdr reader, Cycles equirect convention, pbrt PiecewiseConstant2D importance sampling, density 3x3 max-filtered else hot texels firefly). LampInfo is 128 B (p_env, env_rot, env_dim); sample_lamp picks env first (ls.m = -2), env_mis on escape. FilmRenderer.env_nee=False gives BSDF-only reference.
- Thin lens: Camera.fstop/focus_distance/sensor_mm; lens radius in cam_up.w, focus in cam_fwd.w; aov.slang samples lens only when on (pinhole goldens unchanged).
- Skin: two-lobe specular = base lobe + OpenPBR coat lobe.
- Component: hdri-overcast (Poly Haven Kloofendal Overcast 2k, CC0; ORRUNFX_HDRI_DIR, envmap.default_hdri()); CC0-1.0 text in packaging/release/licence-texts.
- Gotchas: workflow from main runs main's steps on checked-out branch, so branch must contain recent main (needs packaging/runners/gpu-lock.ps1). Owner: one GPU, run GPU checks only when truly needed.
- Pointers: tests/test_envmap_dof.py, tools/slang/envmap_dof_check.py (cmd= via slang-render.yml).


---
<!-- memory/film-speed.md -->
---
name: film-speed
description: Film render speed, OIDN denoiser, relief cost findings, progressive preview; MERGED, with do-not-retry list
---
- Status: MERGED (OIDN denoiser, relief read fix, progressive film preview worker, fast cold start, denoise-guides folded into film kernel, Windows slicing). Nothing open. Owner goal: real-time-ish; denoiser important.
- Picks: OIDN 2.5.1 (Apache-2.0, bundled; components.toml `oidn`, ORRUNFX_OIDN_DIR, orrunrender/oidn.py). Look rounds = 32 spp + denoise (16 keeps ridges, fine grain needs 32). Judge denoise on detail kept vs raw 256 spp. Never use TdrDelay registry.
- Preview: separate WORKER PROCESS (SlangPy holds the GIL), pref viewport.film_preview, shader cache (renderer.shader_cache_dir / ORRUN_SHADER_CACHE); cold 8 spp ~21 s, restart ~5 s. Worker pipe uses MAGIC+len+CRC32 framing (Windows native code writes stdout). Hardware GPUs only.
- DON'T RETRY: relief march cuts. Measured: baking walk relief height gave no gain (0.469 vs 0.462 s/spp); 2 steps only -20%; h=0 march ~free. The remaining ~0.2 s/spp is extra light paths from displaced skin (the furrow look). Dropping relief loses 21% furrow contrast. Defaults: ridges+creases only (RELIEF_LOD_RAYS 8), walk_relief="exact" for Warp goldens.
- Gotchas: helper fn writing g_guide crashed lavapipe compile (inline writes); Windows slices default 500 ms, min 128k px, 2 queued (Obelisk 6.2 -> ~4 s/spp @1024); GPU gate can be starved by a main `measure` run holding the 4090.
- Next: none approved.


---
<!-- memory/finals-in-app.md -->
---
name: finals-in-app
description: Orrun Render final renders inside the app (Render menu, worker, settings); MERGED
---
- Status: MERGED. App can render finals through the Slang film renderer.
- Code: render/orrun.py (Shot -> orrunrender Scene, Settings, render_scene, output_paths, worker_main); app/final_render.py (FinalRender worker `python -m orrunfx.app --render`, RenderSettingsDialog, RenderResult, shot_from_view); core/render_commands.py (get/set_render_settings, render_final; agent group "render"). Scene format 11 added Scene.render (settings later at 12). Scene.sky gradient (res.slang g_sky). Rendered view: film preview gets the whole shot (RenderedView._whole, core gets core_scene(shot)).
- Decision: characters without brick stores render as posed skin mesh + skin shading.
- Known gaps: sand grains (need a grain primitive); agent render_final in the live app runs on the UI thread and blocks the window.
- Shots: vk-viewport.yml dispatch script=finals (tests/app/finals_shots.py).
- Local test env: PYTHONPATH=src:packages/splatchar/src:experimental/orrun-render/src; lavapipe works. Local ui_monkey test_rearranging_panels segfaults on main too (env issue).


---
<!-- memory/fr7-gates.md -->
---
name: fr7-gates
description: FR7 gates toward rc.1 (hero props + finger skin + vellus vs Cycles/Mitsuba); nightly cron, blockers
---
- Status: gate code MERGED (PRs for fr7 bench and budgets); nightly cron 11:20 UTC on main runs only=fr7 on Obelisk. First budgeted cron result still to inspect (check-in 2026-12-18 13:40 UTC). Film hair/shells has since merged, so the finger gate should now run on film.
- Gate design: hero = Khronos props (SciFiHelmet, AntiqueCamera, Corset, Avocado) via U1 import vs Cycles glTF (bench/field_reference.py): FLIP <= Cycles noise floor + 0.03 frame+edges, no specks, hero VRAM <= 16 GB. Finger skin = capsule, ior 1, spectral film vs Mitsuba volpathmis with a real 60 um epidermis mesh: per region (lit/terminator/shadow/silhouette) FLIP <= 0.03, dE of region mean <= 1. Vellus vs Cycles Principled Hair HUANG (Mitsuba hair is Chiang, not ours).
- Code: orrunrender/bench/fr7.py, bench/fr7_ab.py (blind A/B HTML), tests/test_fr7.py, tools/slang bench.py section fr7 (not default) + gate.py; slang-render.yml nightly + publish job (look-tests release, "Look check: fr7" issue).
- Blockers fixed: helmet import timed out at 200 min (texel cell 1000-3000/axis): hero props in child processes with budgets (fr7.BUDGET_S), import cap FR7_PROP_CELLS 512.
- Gotchas: bench/cycles.py add_curves needs python ints (bpy 5.3); U1 import reads textures with Qt (QT_QPA_PLATFORM=offscreen, libEGL); local hero import on lavapipe is very slow, rely on the 4090; do NOT dispatch while Obelisk queue is busy, use the cron.
- Next: read first cron numbers, fix what fails, publish the A/B page for the owner.


---
<!-- memory/gamma-qt-reskin.md -->
---
name: gamma-qt-reskin
description: Qt-side Gamma reskin (GammaStyle, node restyle); merged; gotchas and leftovers
---
- Status: merged (PR 424, owner approved shots). Fixes the "looks like a web app" feedback on the Qt side; in-view glass moves to the Vulkan pass (see stack-round-2026-12-15).
- Code: app/stage/gamma_style.py (QProxyStyle over Fusion, installed by theme.apply_app_theme; app property "orrunfx_gamma" signals it is on since app.style() is the QSS wrapper). theme.strip_painted removes QSS painting from buttons/fields/menus/tabs/scrollbars/tooltips and drops QMenu/QToolTip and "::" sub-control rules (any padding on QMenu::item hands painting back to QSS). glass_tokens.py is owned by the viewport thread.
- Rules: caps via wants_caps (<=22 chars, <=3 words, no ._/\:@), override with widget property caps=False/True. Node look: STORY_LINES mid 0, left family edge, no shadow/pills, wire.idle neutral, wire.live cyan.
- Gotchas: a Python exception in a QStyle override segfaults PySide (overrides wrapped in _safe, fallback Fusion); use SH_Menu_FlashTriggeredItem; ty wants "# ty: ignore[...]"; nested QHBoxLayouts broke the 200% zoom test; Windows mid cards have no story (io row) and port hit area is capped at 40% of card width.
- Shots: tests/app/gamma_shots.py (xvfb-run -s "-screen 0 3840x2160x24"), CI ui-shots.yml artifact; owner shots in screens/2026-12-15-gamma-reskin/.
- Not done: Sculpt brush icon shelf (panel on unmerged branch); bottom arm chip/prev/next not joined.


---
<!-- memory/grown-bodies-bent-poses.md -->
---
name: grown-bodies-bent-poses
description: Finding bones in bent-hand MRI scans, learned pose change of the skin field, knuckle gate
---
- Status: pushed on claude/project-thread-vtbbml (PR 453). Field npz includes a pose grid learned from 41 usable bent scans; held-out fist error 2.5 -> 1.5 mm median.
- Method (no SAM, CPU, ~8 min/scan): find_palm.py locates the metacarpal block of the pose-1 scan (random rotations x FFT masked NCC at 2.5 mm); fit_bones.py fits each bone proximal to distal by brute-force joint-angle search on NCC of a TIGHT patch (5 mm radius, 0.5 mm samples, coil shading divided out); pull_back.py maps scan skin to rest space; pose_changes.py writes the pose grid (--hold NAME for held-out test).
- Lessons: 7 mm patches at 1 mm fail in a fist; joints turn about the parent's head centre (5.5/3.5/2.5 mm back from the gap for MCP/PIP/DIP); thumb MCP/IP need both axes +-90 deg; orient the palm normal to the palm side or flexion's sign flips; flexion is negative.
- Exclusions: s01p07/p08 (gel block), s03p08 (pull-back 8 mm). Rule: bone NCC median >= 0.6 and min >= 0.4.
- ROOT CAUSE found: pose change was learned against smooth-weight carry (skin_field.carry) but posing used cage bind weights; fix = GrownHandPose.sheet_points starts from carry (POSE_CARRY) then adds the change; apply at the sheet, not the cage.
- Gate (owner agreed): KNUCKLE_VALLEYS 0.8 mm mean valley (real fists 0.4-1.8 mm), tissue 1.5-5 mm. Fist bench now passes valleys; middle knuckle tissue 5.02 mm (limit 5.0) fails by 0.02.
- Open: fist_check fails (3 verts 0.09 mm inside other skin; fingers closed too close). Real fix: fist closure (_clearance) measured on the posed sheet incl. pose change, not the rest field. FIST_PRESS 2.5 was tried and reverted (gate metrics noisy at 0.01-0.05 mm).
- Gotcha: background jobs die when a turn ends in cloud containers: run long jobs inside one turn.


---
<!-- memory/grown-bodies-mri.md -->
---
name: grown-bodies-mri
description: USC hand MRI download, bone finding methods that work/fail, registration pipeline
---
- Source: USC Hand MRI (Wang, Matcuk, Barbic 2020; CC BY 4.0), 4 adults x 12 poses = 48 scans, ~57 MB zips. Host viterbi-web.usc.edu. Keep the attribution in NOTICE.
- Download quirk: PHP session expires ~30 min and a reused session returns the SAME file; use a FRESH cookie jar per file (GET download-file.php?file_id=N, GET form.php with the owner-approved name/organisation, GET download-file.php).
- Scans differ: s01 368x512x512 16-bit (fingers along axis 0); s02 small LEFT hand, turned 90 deg; s03/s04 8-bit 1674x1644 palm-plane slices with undocumented pixel size (calibrate from anatomy; repo tool load_scan_big.py).
- SAM 2.1 (CPU) bone tracing works only with the video predictor seeded by add_new_mask (smallest image-mode mask at mid-phalanx), on OPEN hands. Patch BFloat16 crash (keep maskmem_features float32). ~50 min/scan CPU.
- Don't retry: chaining image-mode clicks, negative ring clicks, intensity-only fits, 3D threshold segmentation, skin-only skeleton placement (7 mm off).
- Registration only needs per-ray centrelines, radii and joint positions (thickness is measured against OUR grown bones). Pipeline: track_all -> rayprofile -> joints -> register (per-bone affine, MRI skin level set pulled into grown REST space = the skin field, no mesh). Bone weights = smooth softmin of distances to bone axis segments (sigma 4 mm); binding()/envelope terms give square seams.
- Subject bones are ~8% shorter than grown defaults at equal hand size; flat index/pinky fingertips are mould artefacts.
- Gotchas: don't name a script profile.py (shadows stdlib); kill stray runs by PID; tools now in packages/splatchar/tools/grown_hand/mri/.
- Next: continue in grown-bodies-skin-field.md (field is built and shipped).


---
<!-- memory/grown-bodies-skin-field.md -->
---
name: grown-bodies-skin-field
description: Four-person MRI skin field shipped in repo; averaging lessons, fingertip/nail fixes, open faults
---
- Status: field shipped in PR 453 (branch claude/project-thread-vtbbml): packages/splatchar/src/splatchar/grown/skin_field.py + data grown_hand_skin_field.npz (1 mm, ~4 MB incl. pose grid, coarse 2 mm whole-range grid). Built by tools/grown_hand/mri/ (align.py groupwise demons sigma 4 mm cap 5 mm, then 1.2 mm Gaussian on the SDF).
- Averaging: trimmed mean with 4 subjects is lumpy and dropping an outlier leaves steps; use smooth Cauchy-weighted mean (1.5 mm, 3 rounds). Scans carry the mould's 1-3 mm ripples ("burn victim"): 1.2 mm filter, 2.0 mm is too soft. Don't ship 0.5 mm (14 MB; differs 0.04 mm p99).
- Cage vs field: posing CAGE mesh sits up to 2.7 mm off the smooth FIELD; anything built on the cage shows faults on the field (snap creases, samples, nail bed to the field).
- Fixes done: ridge-free fingertip band (Skeleton unroll=_tip_unroll in recipe_maps); nails measured on skin; nail_sdf cut to the upper half; FINGER_GIRTH (0.875, 0.954); TIP_TO_PALM 2.0 mm.
- Open: ridge pinch at one tip side; wrist join ridge (real fix = P2 arm); thumb base wrinkles; 6 /code-review items in C3 posing (wrinkle gain cap recipe.py:438, second contact pass posing.py:296, _palm_point ray recipe_maps.py:448, shared relief store field_gpu.py:2631, flesh solver with sheet posing.py:256, corner_gains shell.py:481).
- Rest pose: pinky spread 17 deg vs scans 16-29 (moulded hands); relaxed 5-10 deg rest offered, owner undecided.
- Film-mode renders: see grown-hand-film-look.md. Bent poses: grown-bodies-bent-poses.md. Always test renders on the owner's Windows PC too (real target).
- Next: all of the look work lives in PR 453; owner reviews shots before merge.


---
<!-- memory/grown-bodies.md -->
---
name: grown-bodies
description: Grow characters from traits -> bones -> tissue -> skin bricks; phases, decisions, data sources, gotchas
---
- Branch claude/project-thread-vtbbml, PR 453 (carries C3 shell/posing code). Do NOT merge until the look is fixed and the owner has seen real-app shots.
- Phases: P1 grown hand; P2 whole skeleton = rig skeleton + heredity + live regrow; P3 muscle/fat + body skin + sculpt; P4 distilled soft-tissue solve (field-native posing); P5 strain detail + face.
- Decisions: creator = analytic proxy (<100 ms) with refinement behind; drag/sliders drive bone/muscle/fat; small clamped skin sculpt; genome stack L0 traits, L1 anatomy deltas, L2 skin offsets, never baked. Grown bones ARE the rig skeleton. Contact comes from anatomy (owner-part field).
- NO polygon model lives in the product: scans are used once in a build tool; ship only the fitted model (few MB). Skin = own sliding brick store, never the raw anatomy SDF surface.
- Data: bones from OpenHands (CC BY-SA) + Z-Anatomy via tools/grown_hand/. Real skin data = medical imaging: USC Hand MRI (CC BY 4.0), TotalSegmentator CT (CC BY 4.0, trunk), Pediatric-CT-SEG (trunk). Smithsonian casts = validation only. HSRD-100 is CLOTHED (useless). Ship mean + anthropometric scaling; no learned modes until 50+ subjects. Gate vs Greiner 1991 hand survey.
- Don't retry: per-bone tissue field ("flesh abomination", 3/10); Anny/MakeHuman hand (owner: unacceptable detail).
- Gotchas: Z-Anatomy .l meshes are mirrored; C3 hand_pose bends tips wrong past 90 deg (use grown_hand.fist); bone_transforms takes joint WORLD frames; registered template needs relax(); orrunfx must not import orrunrender (tests/test_layering.py).
- Code: packages/splatchar/src/splatchar/grown/ (hand.py, skin.py, skin_field.py); benches python -m orrunrender.bench.grown_hand / .c3_posing.
- Next: see grown-bodies-skin-field.md and grown-hand-film-look.md. Later ideas: field-native tissue solver on bricks, morphoelastic growth for age; no legal child scans.


---
<!-- memory/grown-hand-film-look.md -->
---
name: grown-hand-film-look
description: Film-mode look of the grown hand (PR 453): what was fixed, skin colour model, judge scores, next steps
---
- Status: branch claude/project-thread-vtbbml head ~64d9907 (PR 453, unmerged; owner reviews shots). Judge scores plateaued 5-6/10 vs photoreal; stop blind one-tweak rounds (judge drift +-0.5).
- Process rule from judges: gate first (bench/look_gate.py: octave spectrum, orientation, chroma blotch scales), then light/lens, then fit. One GPU run per round. Renders go to the owner's PC GPUs (slang-render workflow, label gpu-render); RunPod is out of credit. Whole-hand shots + OIDN guides hit VK_ERROR_DEVICE_LOST on Windows (fingertip raws fine; whole hand opt-in via GROWN_FILM_HANDS).
- Fixed: "orange skin" = pod script wrote linear sRGB to PNG; use orrunrender.display.to_display (AgX). Nail plate (layer split bug, quadratic bed fit gave blobs -> RectBivariateSpline smoothing), nail fold lip, ridges 12 um, free edge, HDRI 0.25 + 15 W softbox + DOF merged from main.
- Skin colour: new layered model (scattering epidermis, MC tables data/skin_epidermis.npz; Scene.skin_model "layered" default, old scenes "absorbing"); NIST 100 spectra dE 0.76. skin_lab_jacobian.json is stale: regenerate on GPU. Fit scripts in characters/skin-data/.
- Owner feedback: nail must be frosted, not see-through; last round (plate transmission 0.35, rough 0.3) dispatched, result not yet judged.
- Reference photos: owner to place Fingertips_macro.jpg, Human_skin_close-up.jpg, Light_skin_and_hair.jpg in characters/reference-photos/. Wikimedia rate-limits this IP: fetch one file at a time.
- Next: judge the frosted-nail round side by side with photos; then fit nail (about 20% shorter/wider per Jung 2015), bed gradient, lunula, relief to photo stats, mottling, vellus; skin colour variation, pores, deeper creases. Don't retry: tweak-and-judge loops without photos.
- Gotchas: trace a store alone (C2.trace) before a GPU round; pod checkout_ref needs full sha; artifacts proxy-blocked, so scripts print base64 PICTURE-BEGIN/END to the job log; no Vulkan ICD locally (lavapipe via apt works but 4 spp is noise).


---
<!-- memory/hair-cloth.md -->
---
name: hair-cloth
description: Hood-over-hair gates, hair volume shell design, solver backend choice, check rules
---
- Done (PR 369 merged, fixes #365/#239/#251): hood-over-hair is chaotic on CPU too, not GPU-only. Gate measure = odd crossings from root, thresholds unchanged, 4 fixed nudged seeds must all pass (gates carry gpu_repeat). Two-way VBD cloth collides with a hair volume shell (hair/hull.py, centred on the roots' sphere fit); Hair Object v2 (cloth_rests_on_hair), v1 keeps old behaviour.
- CPU result: two-way 0% on 5 seeds; one-way 3.6% (gate 5%). Open: one-way margin on CUDA.
- Backend: "auto" now picks VBD for cloth->hair lagged coupling; _hood pins VBD (on the 4090 auto had picked ZOZO, one-way with no volume shell). ZOZO stays worth keeping (guaranteed contact, stiff leather) but is one-way, one run per machine, own process, patched fork. NeDO (Apache 2.0) passed all hood gates two-way 8-15x faster (see the cloth NeDO vs VBD docs in cloth/nedo-vs-vbd/).
- Owner rule: never list hand-run steps; all 4090 checks are automated by CI.
- Before rc.1 on the 4090: hood repeatable bit-identical; both gates, all seeds, several repeats (worst value); clean GPU nightly; look at the hood once (sits on hair, no root poke-through). Watch the first CUDA two-way on VBD. Later idea: hair volume pressure inside VBD's implicit solve.
- Docs: HAIR.md; AGENTS.md hair group (set_coupling cloth hair one_way/lagged).


---
<!-- memory/hands-on-modeling.md -->
---
name: hands-on-modeling
description: Hand-driven Edit/Sculpt/Rig modes (no agent): phases, merged work, conventions, remaining plan
---
- Goal: poly-style hand editing of field models, manual character sculpt, manual rigging incl. mechanical (hinges, pistons, gears); bar = better than Blender/Houdini. Modes: Object/Edit/Sculpt/Rig (Pose + Weights inside Rig), Ctrl+Tab pie kept.
- Merged: M0 bevel profiles (PR 350), M1 Edit mode (PR 364), R1 mechanical rigs (PR 367), R2a bones/IK/weights (PR 376), R2b soft weights (PR 425), M3 sculpt (PR 455/456, see sculpt-bricks). Docs: EDIT_MODE.md, RIG_MODE.md, SCULPT_MODE.md.
- Core idea: hand edits = one Field Edit node of ops on NAMED features (hull.+z, hull.+z|hull.-y) that re-apply on upstream change; primitives auto-promote to splatchar.model.cage when an edit needs freedom (cage promotion keeps the node id so binds survive). Code: fields/features.py, edit.py, select.py, edit_commands.py, rig/ package, app/edit_mode.py, rig_mode.py.
- Conventions: selection token edit.select = #FF6200 (Blender orange; must be >= 0.12 OKLab from amber); new nodes need a `summary` sentence + ORRUNFX_UPDATE_NODE_CONTRACT=1; menu items Title Case; no QColor(numbers) in app/; never `ruff format src/`. Rig: snapped axis sign = first nonzero component positive; piston barrel/rod bodies can't be shared by other joints.
- Remaining: M2 poly cage (start from unified.quadmesh.remesh; keep shape-per-face + "crease" group), R3 creature plan editor, M4 power tools (incl. welding brush, see sculpt-bricks). Each phase = fresh thread, ONE PR.
- Rig R2b open: GL viewport can't compile the skin node (CPU trace ~1.2 s); weights are a dense grid not bricks; FR9 shell hookup (SkinStore.deform is the forward map).


---
<!-- memory/moonhome-runner.md -->
---
name: moonhome-runner
description: Second GPU PC (MoonHome, RTX 4080) as CI runner; labels, setup, rules; done
---
- Status: done and merged (PRs 516, 518, 519). Details: docs/CLOUD_GPU.md.
- Labels: `local-gpu` = 4090 only (gpu-tests, bench.py speed gates, FR7, device loss; vk-viewport stays pc-ci). `gpu-render` = any PC GPU (obelisk + moonhome); slang-render cmd runs use it; dispatch input gpu=4090 forces the 4090. look-test/pyro-look not moved (need Blender + system Python).
- MoonHome runner: C:\actions-runner, NOT a service; scheduled task GitHubRunner-moonhome runs at logon (interactive, no password; the owner has a PIN only, never ask for the account password). Job guard hook is a bash wrapper (PowerShell execution policy blocks .ps1; runner splits paths at spaces).
- MoonHome also hosts another repo's runner (old-wars-child): never touch it. Don't run setup-runner-services.ps1 there (it refuses). Obelisk's installed job-guard.ps1 still needs PR 518's copy (admin rerun of setup).
- GPU lock is fetched from $GITHUB_SHA (PR 519), so older branches without gpu-lock.ps1 still work.
- Known: Windows VK_ERROR_DEVICE_LOST on denoise + whole-hand shot (same on Obelisk); 4080 timings: nail_side 214 s, pad 112 s @64 spp.
- Remote Control env "MoonHome (No folder)": pass its environment_id or work lands on Obelisk.


---
<!-- memory/motion-blur-ocio.md -->
---
name: motion-blur-ocio
description: rc.1 blocker: motion blur + OCIO colour on film; OPEN, design picks
---
- Status: IN PROGRESS (started 2026-12-18). Branch claude/project-thread-tyfsto from main 8c6fd9e. Scene FORMAT 14 is ours; scene-composition takes 13, so merge after it. Source: judges/2026-12-18/roadmap/VERDICT.md (kael-renderer.md sec 1).
- Picks: per-sample shutter time (pbrt-v4/Cycles model); moving objects re-queried at the sample's time on portable hardware RT (hero-task pattern in scene.slang scene_query; hero tasks filter inst != hh). REJECTED: NV motion extension (4090-only, lavapipe cannot), time-sliced TLAS (strobing).
- OCIO: opencolorio 2.6 wheel (BSD); built-in ACES 2.0 CG config plus our AgX as an OCIO view (baked LUT of display.py curve, so no look change); GPU = 3D LUT baked from the OCIO processor, sampled in post.slang. Render primaries stay linear Rec.709 (inputs converted). Live moving viewport: no blur (film/Rendered preview only).
- Code touchpoints: display.py (numpy AgX), post.slang agx_display, look.py (ACEScg->709 at input), scene.py Scene.camera_prev/next (Vector pass), scene.slang scene_query.
- Next: implement shutter-time sampling + OCIO LUT path, add components.toml + docs/COMPONENTS.md entry for opencolorio, bump format to 14 after 13 lands, add old scene to tests/data/scenes.


---
<!-- memory/neural-bricks.md -->
---
name: neural-bricks
description: U5 neural bricks test results; shape codes parked, NTC chosen for textures
---
- Status: test finished, no PR. Branch x8jvba (experimental/neural-bricks/) is reference only.
- Result (4090): helmet 81k bricks; u8 zstd-19 already 166 B/brick. Neural per-ray SDF decode 22-42x slower than u8 (coopvec), 270-1100x plain; edges 3-4.6 cells off, 0.5-2% sign flips; G1C8 64 B/brick (8x memory).
- DECISION (owner): neural SHAPE codes stay parked. DON'T retry per-ray neural SDF. Revisit only when VRAM/disk is binding (tens of millions of bricks), as load-time decode only, never per ray.
- Texture side: NTC 0.31 B/texel beat half-res BC (0.875) but 12 dB under BC full in quick training; tuned config E reaches 41.7 dB base / 36.1 normal at 0.875 B/texel (BC full 51.9/44.3). BC stays default; NTC became the low-memory tier (see neural-textures).
- Gotchas: slangpy ComputeKernel.dispatch ignores **kwargs for globals (pass vars={...}); lavapipe runs ray queries but not coopvec; download.pytorch.org blocked in cloud container.
- Pointers: judges/2026-12-15/neural-bricks/SUMMARY.md and NTC-TUNING.md.


---
<!-- memory/neural-textures.md -->
---
name: neural-textures
description: NTC low-memory texture tier on Slang (config E); MERGED, gates and gotchas
---
- Status: MERGED. renderer textures = full | neural | auto; spectral film stays full. App wiring is in surface-textures-app.
- Design: config E = grids 1/2,1/4,1/8 x 4/8/16 ch, 4-bit, H96, 2 hidden; latents as extra per-(brick,facing) tiles; one MLP per store decodes 8 ch; bake in Slang on GPU (no torch in app), cached by content hash (bake VERSION 2: train at random in-tile points, not texel centres, else grid artefacts). NTC code behind link-time constant so off path is free.
- Gates (4090): colour 43.8/47.2 dB (centres/between), normal 42.1/45.2, FLIP 0.031 overview / 0.040 close-up, 1.26x full ms/spp (coop), 1.64x plain, bake ~141 s, ~1 B/texel incl MLP.
- Gotchas:
  - Keep ONE MLP decode call site (only field_shade_nm decodes); inlining at every tile_read gave VK_ERROR_DEVICE_LOST.
  - Lavapipe has no coopvec (folded behind constant); ntc_mlp_coop spirv-only (D3D12 fails coopVecMatMulAdd).
  - Windows TDR: render() times 1 spp then caps chunk to DISPATCH_BUDGET_S 0.25. Gate Windows, not only Linux pods.
  - Linux: set GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 (flip_evaluator libgomp vs NVIDIA Vulkan).
  - All program loads go through r.load_program/link.
  - Review with labelled side-by-sides + zoom; texel-centre PSNR hid a grid pattern.
- Next: neural skin materials test as viewport tier.
- Pointers: slang/ntc.py, ntc*.slang, bench/ntc_bench.py, tests/test_ntc.py, judges/2026-12-15/neural-bricks/NTC-TUNING.md.


---
<!-- memory/node-editor-scale.md -->
---
name: node-editor-scale
description: Qt node editor at 1k-50k nodes: measurement, owner decision (keep Qt), fixes in PR 433, remaining gaps
---
- Decision (owner): keep Qt, fix it (no GPU node editor; a GPU canvas = 10-15 days, only worth it for 10k+ whole-graph views). Fixes landed in PR 433 (merged with the node-look change, see node-look-panel).
- Measured shipped at 50k: pan/drag 300-400 ms/frame, click 3 s, near-zoom click O(N^2), open/edit 43 s. After fixes (hosted Windows 50k): pan/zoom ~5 ms, open 2.4 s, edit 270 ms.
- What the fix does: own card picture LRU (_CardCache), _zooming + 150 ms settle, OVERVIEW level 0.4, lazy `lay` property + refresh_visible, _update_items diff by id, _no_gc (GC was half the edit), grid tile, cached bounds, _keep_index_rect (unset scene rect forced a full bounds pass per scroll), TOKENS_VERSION in theme.
- Bench: tests/huge/node_editor_bench.py (+ nightly gate); workflow node-editor-scale.yml on PR paths. Results in judges/2026-12-15/node-editor-scale/SUMMARY.md.
- Open: edit bar 100 ms is a warning (floor = comparing 50k fresh records): needs engine-side change lists.
- Gotchas: hosted VM CPUs vary ~2x (compare within a job only); Windows logs partly UTF-16 (grep -a REPORT_JSON); PC runner obelisk-2 runs as a service with no desktop, so only open/edit/click numbers are meaningful there; synthetic wheel needs rest_pointer() first; bench --frames 20 makes drag200 a click, use 30.


---
<!-- memory/node-look-panel.md -->
---
name: node-look-panel
description: Node card look redesign picked by judge panel and owner; merged in PR 433
---
- Done: owner approved and PR 433 merged. Files: judges/2026-12-15/node-look/ (SUMMARY.md, mockups/final.png).
- Problem was: 107 node types in 12 categories had only 7 family colours, three near-identical blues, family shown by a 3 px edge.
- Picked: Rafe's lit obsidian card + Theo's solver solid slab and sim-zone brackets + Vael's crests. Seven families geo/mod/fld/emi/sim/hair/out with medallion + crest per family; Create #97E980, Modify #9EB5D0, Field #E96CA1, Matter #9C8AD1, Run #E8F5FC, Hair #BCA275 (nudged off cyan/amber); worst CVD pair dE ~21 (a 7th colour drops it to ~16). Sockets 14 px with dark outline, shape per data kind. Cooking = cyan (amber means latched in Gamma). Field stays ONE family.
- Code: render/node_look.py (FAMILY, NODE_TOKENS family.*), app/node_editor.py; look only, no node version needed.
- Next: nothing pending; any further colour change must keep the CVD check.


---
<!-- memory/node-networks.md -->
---
name: node-networks
description: Houdini/Geometry-Nodes-class node graph track N1-N6: merged phases, design decisions, gotchas, next phase
---
- Priority track just below the renderer; nodes must "tell the story" of what they do. Merged: N1 node look (PR 349), N2 editing speed (PR 353, scene format 7), N3 subnets/network layer (PR 352, format 8), N4 zones + Bake (PR 371), N5 forces/gas/particle nodes (PR 410). NEXT: N6 bundles/closures + visual kernels (fresh thread, owner go).
- Decisions: nested networks in ONE flat graph (node["net"] + graph["nets"]; no SOP/DOP contexts). Zones = start+end nodes paired by a "zone" wire; core/zones.py (ZoneCache, ORRUNFX_ZONE_CACHE_MB, Bake under ORRUNFX_BAKE_DIR). Gas rides the geometry wire as voxel points in group `gas`; no mesh/field colliders in gas yet.
- Code: render/node_look.py (look, DECOR_TOKENS), core/node_story.py (sentences), core/network_edit.py + network_commands.py (group "network"), core/nets.py + net_commands.py (group "subnets"), core/zones.py + zone_commands.py (group "zones"), core/gas_nodes.py, core/particle_nodes.py, core/node_help.py (F1 cards), app/node_editor.py, node_decor.py, node_nets.py, node_zones.py.
- Gotchas: ty ratchet (use scoped Qt enums in new files); tests/app/ui_lint_baseline.json; app/ files may not hold hex colours; menu items Title Case; previews on a Python ThreadPoolExecutor (QThreadPool deadlocked on view teardown); integer params must be sent as int; broken edits kept only when Engine.keep_broken_edits (app sets it).
- Scale and look follow-ups: node-editor-scale, node-look-panel.


---
<!-- memory/paint-on-bricks.md -->
---
name: paint-on-bricks
description: Texture painting on bricks (human + AI via MCP): phase A merged, P1 PR open, remaining phases, gotchas
---
- Brief: materials/paint-on-bricks/BRIEF.md and LAYERED-MATERIALS.md (project files). Existing numpy Paint engine in packages/splatchar/src/splatchar/paint/ (surfels + UV only); docs/PAINTER_PARITY.md is mesh/splat era.
- Done: Phase A (PR 504 merged): OpenPBR 1.1.2 + MaterialX schema orrunfx/look/openpbr.py, lobes in slang/principled.slang, PMat 96 B, FCHANNELS "emission"/"openpbr_mask", export unified/texture_export.py (File > Export > Textured Mesh).
- Open: P1 = PR 520, branch claude/project-thread-wia5k3, auto-merge OFF until owner OKs shots (sheets in materials/paint-p1/). Design: Field Paint node (stack JSON, recooks on upstream edits) -> src/orrunfx/paint/ + paint.slang; FCHANNEL "aniso" (slot 9). Added scope: procedural "brushed" smart material (groove normal/roughness + anisotropy along strokes); fine marks need texels < pitch/3 (paint resolution 1024 on small props) plus a coarse "bands" term.
- Remaining order: P2 Paint window + live Slang brush; P3 AI bake-off (TRELLIS.2 MIT lead; Hunyuan3D-Paint 2.1 licence excludes EU/UK/KR = reference only); P4 paint survives edits/poses, UV bake only at export; then strata (layered materials: OpenPBR base + sparse strata with thickness tiles; film exact MC, viewport Belcour/neural; export flattens).
- Owner wish: procedural photoreal WELDING brush (beads, spot welds, heat tint, spatter; research published bead geometry first), goes in a sculpt/paint phase PR (doc row in docs/SCULPT_MODE.md).
- Gotchas: SlangPy kernels need ONE global [[vk::push_constant]] ConstantBuffer; brick_query band is clamped (corner texels need grid search + Newton); g_f_r rows are per FIELD; stack data offsets use DATA_ALIGN=256 units; Engine mixins must not share private method names; orrunfx may not import orrunrender; pillow not a core dep (PNG via QImage).
- Shots: slang-render dispatch cmd=tests/app/paint_shots.py gpu=any app=true, ref=branch name (short SHA fails); artifacts proxy-blocked, scripts print base64 to the log. Renderer CPU tests on main are slow (issue 476), not P1.


---
<!-- memory/pr-shepherd.md -->
---
name: pr-shepherd
description: Playbook for opening, queueing and unsticking PRs on the org repo ArcNyteCreations/orrun-fx
---
- Opening a PR for another thread: assign ToraEch; body top = claude-projects-attribution comment + requested-by line; auto-merge via PUT pulls/N/ccr/auto_merge merge_method=squash. Never open a stacked PR before its base merges (merge base's final head first, then main). Modeling/sculpt PRs: auto-merge OFF until the owner approves shots.
- Queue: no REST dequeue; a queued branch can't be pushed (fix goes in its own small PR); dequeued PRs lose auto-merge (re-PUT). After pushing to an auto-merge PR check runs exist on the new head, else PUT update-branch; conflicted PRs get no runs. Don't re-queue a PR dropped twice for the same test. Rerun cancelled-by-outside-cause runs once (rerun-failed-jobs).
- Shared CI breaks: check open ci-broken/flaky issues first; else open one (assignee ToraEch) + small PR. Blocked PR with green checks but no test jobs = invalid workflow YAML (": " in an unquoted step name).
- Rules enforced by tests: QTimer.singleShot needs a context object; no wall-clock asserts (check_speed/assert_fast); command API frozen (deprecate in core/api.py); cargo fmt + clippy -D warnings; sub-pytest must drop ORRUNFX_* + PYTEST_ADDOPTS; no always() on self-hosted jobs. Local tests: PYTHONPATH=$PWD/src QT_QPA_PLATFORM=offscreen.
- Known errors: installer "cannot find path" = shipped path > MAX_PATH (issue 485/PR 486); "worker crashed" on Windows = pytest-timeout (see faulthandler dump); jobs killed mid-run show BlobNotFound (rerun once).
- GPU: obelisk + obelisk-2 share ONE 4090; GPU jobs call packaging/runners/gpu-lock.ps1 -Acquire. RunPod: `runpod pick` waits for the local 4090 when balance < $1. slang-render + vk-viewport PR runs need the `gpu` label. Auto mode blocks cancels and labels: ask the owner via card.
- Open items: PR 453 anatomy held (C3 ships only inside it); PR 517 (FR7 reference cache) auto-merge, check nightly logs "reference ...: cached"; dependabot PR 324.
- Next CI work starts in a fresh thread.


---
<!-- memory/prerelease-roadmap.md -->
---
name: prerelease-roadmap
description: Pre-release (0.1.0-rc.1) scope, order and owner decisions; where the plan files live
---
- Plan files: docs/handoff/ROADMAP_FULL.md, TRACKS.md (check new work against it; has a "Held and dropped" list), PRE_RELEASE.md. UI decisions (Gamma bible) win where they disagree.
- Candidate = 0.1.0-rc.1, a versioned Windows-only installer as GitHub pre-release on the preview channel. Order: scope confirmed (done); green main + crash safety; version/release workflow, frozen formats/API, licences/components; deep judge round after the whole Gamma chain + docs; all gates on the 4090 at one commit, then tag.
- Owner decisions: renderer (Orrun Render promoted into the app, Cycles no longer the render path) and unified field (U1+U2 in the app), characters on bricks C1-C6, FR7 hero + finger gates with the owner's blind A/B are IN rc.1. rc.1 also HOLDS FOR SLANG (Slang renderer + viewport pass gates). Ship unsigned.
- Unified-field U1 call was decided from colour-research numbers (fitted BC7 tiles reach texture quality at 46-60% memory); no field renderer render test.
- Track 2 just below renderer: node networks (Houdini/GeoNodes-class, phases N1-N6, design first).
- Post-rc.1, not started: "AI can drive the app" (MCP server over the command layer, render-and-look loop, safe undo; first assess how well an AI drives it now; see docs/AGENTS.md).
- Latest additions: the three blockers decided 2026-12-18 (roadmap-round-2026-12-18).


---
<!-- memory/release.md -->
---
name: release
description: Version source, tag-driven release job, update channels, licensing decisions; rc.1 not yet tagged
---
- Version lives only in src/orrunfx/__init__.py (`0.1.0-rc.1`, SemVer); pyproject is hatch dynamic; CI builds `X+ci.N`.
- Release = push tag `v<version>` on a main commit, only on the owner's go. windows-app.yml builds/tests; job `release` publishes installer, SBOM, sigstore bundles, SHA256SUMS.txt; `-rc` = pre-release (preview channel). The release job also needs `orrunfx.cloud.full_runs check` (tests, gpu-tests, ui-stress passed on the tagged sha) and the `clean-machine` job (packaging/cleanmachine/clean-machine-test.ps1).
- Notes: packaging/release/notes.py <tag>. Known limitations: packaging/release/known-issues.md (`- #issue fixed-by #PR: text`, auto-dropped once the fix is in). Update check: src/orrunfx/updates.py (prefs updates.channel auto/preview/stable/off). Docs: docs/RELEASES.md, docs/LICENSING.md.
- Decisions: ship unsigned for the pre-release (release notes say so; signing before stable). Licences: warp-lang bundles NVIDIA CUDA pieces (non-free), so a GPLv3 sec 7 CUDA linking exception (LICENSE-CUDA-EXCEPTION.txt, agreed by the co-copyright holder) plus voice FX (GPL) run in own process `orrunfx.exe --voicefx` that never imports Warp. API 1.0 frozen by tests/data/api/commands.json. Components: ComfyUI/SDXL removed; `hidden` field hides paused film-audio models.
- Not done: B32 node goldens; keep PRE_RELEASE ticks (2.4, 2.5) current. rc.1 gating and scope: see prerelease-roadmap, roadmap-round-2026-12-18.


---
<!-- memory/renderer-field.md -->
---
name: renderer-field
description: Orrun Render field phases FR0-FR9, brick read contract, owner quality bar, decisions
---
- Status: FR0-FR9 all merged; renderer moved to Slang/Vulkan (see slang-* notes). Warp renderer retired; Warp stays only in sims. FR5 Warp viewport PR was closed unmerged (branch dehnq7 is reference only).
- Owner bar: real-time viewport (1080p30 on 4090) AND film quality replacing Cycles for finals; "very best, unheard of quality": pick the more accurate option. Splats are import/export only; no splat renderer or viewport fallback.
- Phases: FR0 harness, FR1 GPU field hits, FR2 tile materials, FR3 U1 reader + golden, FR4 light caches + denoiser, FR5 viewport LOD, FR6 film (skin, SSS, relief recipe, volumes, hero instances), FR7 gates (finger macro with vellus hair vs photo + Mitsuba), FR8 strand hair (Huang), FR9 posed shells.
- Brick contract (stream/1 folder kind "bricks"): L{l}.coord.i32, key.u64 Morton, sdf.u8 (n,512) corners; d=(q/255*2-1)*band*cell_l, band=4, negative inside; tiles r x r texels, BC blocks, axes x:(y,z) y:(x,z) z:(x,y), clamp [0.5,r-0.5] bilinear; multi-mesh prop = several stores + identity instances; layer op "offset" for sculpt; readers must refuse unknown ops; format changes bump version.
- Decisions: hard facing pick; tiles filtered in sRGB then linearised; hero skin tiles f16 (BC6H fails dE<0.5; BC6H for LOD stores); edge data lives in bricks; sharp edges are visible from 8-bit bricks.
- Gotchas: sub-pixel hair widening was built, measured biased, dropped (patch in project files); big Warp kernels need inline=False.
- Pointers: docs/handoff/notes/renderer-field.md, docs/UNIFIED_FIELD.md, docs/BRICK_LAYOUT.md, docs/RENDERING.md, experimental/orrun-render/README.


---
<!-- memory/rigging-r2b.md -->
---
name: rigging-r2b
description: Rig R2b soft weights (merged PR 425): code map, design choices, gotchas, open follow-ups
---
- Done: PR 425 merged (R2a PR 376 before it). Docs: docs/RIG_MODE.md.
- Code: rig/weights.py (volume weights via scipy dijkstra on the inner 26-neighbour grid; strokes add/subtract/replace/blur/smooth/gradient/mirror/normalize; locks; transfer; probe; LRU caches), splatchar model/skin.py (recipe kind "skin", SkinStore Newton inverse, LBS/DQ, WeightGrid with per-cell part labels so no bleed across sub-cell gaps), rig spec "skin" {parts, deform, cells, limit, locks, strokes, transfer}; deform._soft wraps soft parts as "<part>~skin". Agent cmds rig_soft, rig_weights, rig_weight_paint, rig_weight_transfer, rig_weight_probe.
- Design: a part is soft OR bound to one bone (spec refuses both); auto_bind skips soft parts; soft field is approximate distance.
- Gotchas: CI ty ratchet allows 0 diagnostics in new files (run `ty check`); splatchar CI runs `ruff format --check` (format only touched splatchar files, from packages/splatchar); local ruff 0.16 differs from CI 0.17.7.
- Open: GL viewport can't compile the skin node (CPU trace ~1.2 s at res 64); posed wire mesh looked un-updated in one shot (unverified); weights not on bricks; FR9 shell hookup.
- Next rig phase: R3 creature plan editor (after M3). See hands-on-modeling.


---
<!-- memory/roadmap-round-2026-12-18.md -->
---
name: roadmap-round-2026-12-18
description: Judge verdict on roadmap vs finished-app bars and the owner's rc.1 blocker decision
---
- Reports: judges/2026-12-18/roadmap/ (VERDICT.md). Judged on main f8e14cc. No locked choice needs undoing (bricks, Slang one core, Rust core, simkit, brick undo).
- DECIDED by owner: three rc.1 blockers before the format freeze, ~8-10 agent days: (1) time/motion blur + OCIO colour management; (2) scene composition (refs, overrides, time, USD map) + out-of-core hooks in the brick format; (3) a real finger gate (grown finger, photo-matched, vellus on a posed hand).
- Also recommended, not yet decided: viewport all-features budget test + upscaler; one cloth solver (VBD+OGC); FLIP on the MPM grid; sim-to-render shared GPU memory; sim bricks registered in the Rust core; town bench; plugin API; Windows film split passes. Sims items (#5) undecided.
- Scope creep to avoid: strata, paint P2-P4, more snow/smoke look rounds, SPH port, early NTC.
- Next: turn the three blockers into briefs/threads and add them to PRE_RELEASE.md and the roadmap tree.


---
<!-- memory/rt-meshes-lamps.md -->
---
name: rt-meshes-lamps
description: Real-time core support for meshes, lamps, ReSTIR DI, skin SSS, thin glass; state and follow-ups
---
- Status: MERGED. Real-time core (pt.slang/rt.slang) now handles meshes, all lamp types, emissive tris, skin SSS, thin-walled glass. Owner chose full pick: light tree + ReSTIR DI + hybrid SSS (live-view parity only; finals use film).
- Design: mesh tris opaque under MASK_PLAIN; lamp tris NON-opaque (noted via statics s_see_lamps/s_lamp_t/s_lamp_prim); restir.slang + pt.slang restir_spatial; smooth (rough<0.25) surfaces keep NEE+MIS; film.light_arrays() shared by film and core. SSS = Burley diffusion (diffusion.slang, skincoef.slang) + probe rays; skin within ~2% of film.
- Measured 4090 1080p ReSTIR on/off ms: live_lights 30.5/23.7, lamps 27.7/16.4, town400 21.2/13.3, skin 15.8/12.0. ReSTIR noise ~0.4x plain.
- Gotchas: triangles ignore tmin (move origin); thin-glass reflect branch needs beta/(1-p); don't edit .slang while a local test compiles; ear/thin parts ~40% dark (diffusion limit).
- Next (no thread): HDRI world in the core (core sees only env average; light_arrays calls r._env_map if present); thin-part skin (single scattering or slab table); mesh hash-grid cache only if meshes look noisy.
- Pointers: tests/test_slang_rt_lights.py, tools/slang/pod_rt_lights.py, app wiring RenderedView._whole + SlangViewport.set_scene.


---
<!-- memory/rust-brick-core.md -->
---
name: rust-brick-core
description: Rust brick core phases 1-4 (all merged), layout and edit design, measured speedups, what is left
---
- Done and merged: phase 1 PR 409 (sdf.rs, bricks.rs, mesh.rs, layout; docs/BRICK_LAYOUT.md), phase 2 PR 417 (edges.rs, tiles.rs tile_lsq), phase 3 PR 422 (BrickGen edits, docs/BRICK_EDITS.md), phase 4 PR 499 (tile bake to Rust: tile_raster, tile_fit_prep, tile_dilate, BC encoders, brick_rows).
- Twin rule: Rust and numpy twins give the same bits, except sdf_eval and tile_lsq and BC7/BC4/BC5 encode (CLOSE; decode same bits). Numpy reductions use fixed order (_dot3/_seq_sum/_solve3, colour_quality._seq). Golden store test allows tile tol 1.5.
- Measured (4 CPUs): hard 512 build 3.06 -> 0.48 s (with edges 12.6 -> 1.9 s); helmet bricks 505 -> 18 s; helmet import 815 -> 86 s, peak 5.5 GB.
- Edits: BrickGen (gen.rs + unified/gen.py), chunks key>>9, sha256 hashes, dab 1-2 ms; Scene.bricks (format 9); undo charges each generation once at oldest holder; chunk store genstore.py; MCP group "bricks". Sculpt requires the compiled core (native.COMPILED_ONLY).
- Left for a phase 5: materials.facing_normals (~11 s numpy), _tiles_from_finer scatter. Needs a fresh thread/owner go.
- Rules: no new numpy brick build/resample/quantise loops or binary-search lookups; Rust core also owns brick data the GPU rebuilds from after a driver crash.
- Env: venv with `uv sync --all-extras`, `uv pip install -e packages/splatchar --no-deps`, `maturin develop`; helmet import locally needs libegl1 libgl1 libxkbcommon0 libfontconfig1 + QT_QPA_PLATFORM=offscreen.


---
<!-- memory/scene-composition.md -->
---
name: scene-composition
description: rc.1 blocker: scene format 13 composition (USD core subset) + brick manifest v2; OPEN
---
- Status: IN PROGRESS (started 2026-12-18). Branch claude/project-thread-p1fxt0. Owner chose "USD core subset now (L, R, P + time)".
- Scope IN: sublayers, references, payloads, sparse overrides, time samples (transform/override + per-frame brick stores by hash) = scene format 13; USD mapping doc + .usda export of the layer stack; brick manifest v2 (per-chunk bounds/bytes/min-distance), index reader without chunk loads, resident/NONE rule doc.
- Scope OUT: variants/inherits/specializes, USD layer import, actual paging (after rc.1 + town bench).
- Coordination: format 13 is ours; motion-blur-ocio takes 14 and must merge after. No other branch was past FORMAT_VERSION 12.
- Rules: never change scene format in place; add migration and an old file under tests/data/scenes/ (docs/SCENE_FORMAT.md).
- Next: implement format 13 + migration, USD mapping doc, manifest v2 reader.


---
<!-- memory/sculpt-bricks.md -->
---
name: sculpt-bricks
description: Sculpt mode on Rust brick generations (merged PR 456); design and the pending welding-brush wish
---
- Done: PR 456 merged (owner approved shots). Docs: docs/SCULPT_MODE.md, docs/NATIVE_CORE.md "Compiled only".
- Owner decision: Sculpt REQUIRES the compiled core, no numpy twin (native.COMPILED_ONLY); tests/sculpt and tests/app/test_sculpt_mode.py run in the Compiled core CI job only.
- Design: sculpt.rs SculptStroke (16 brushes); LayerGens = base gen (lazy) + work gen per corrective key + mask Canvas; correction = work - base. Band 8 cells (plain), BODY_BAND 16 for correctives. Node param `gens` stores hashes; engine _store_refs keeps them in undo/saves (missing -> replay). Live preview: Engine._sculpt_preview/_sculpt_dirty, 90 ms throttle on geo_jobs kind "sculpt", viewport hook sculpt_bricks(layer, gen, dirty).
- Known nit: sculpt_stroke takes the field at frame 0; animated upstream fields replay.
- Gotcha: GL shots need apt libxcb-cursor0 libxkbcommon-x11-0 libxcb-* libgl1-mesa-dri, xvfb-run, QT_QPA_PLATFORM=xcb ORRUNFX_VIEWPORT=gl ORRUNFX_SCULPT_SHOTS=<dir> python tests/app/sculpt_bench.py.
- Next (owner wish, unscheduled): procedural photoreal WELDING brush set (spot welds, MIG/TIG/stick bead ripples, snap to feature edges between parts) with paint layers for heat tint, heat-affected zone, spatter, slag. Research published bead geometry and heat-tint colour data first; add a doc row in docs/SCULPT_MODE.md in the next sculpt or paint phase PR (not its own PR). See paint-on-bricks.


---
<!-- memory/simkit-phase0.md -->
---
name: simkit-phase0
description: Slang simkit (phase 0) outcome, design constraints and gotchas; merged
---
- Status: done and merged (simkit in src/orrunfx/simkit/, tests in tests/simkit/, CI simkit-tests.yml). Software fallback = lavapipe component (Windows too); vulkan-loader component for driverless Windows; adapter choice in orrunfx.core.vulkan_backend.
- KEY: SlangPy 0.43.1 cannot resubmit a command buffer. Fix = simkit/vkreplay.py (ctypes Vulkan on SlangPy's device; kernels take ONE [[vk::push_constant]] struct of device addresses, so replay kernels are replay-only; SlangPy-path kernels use globals). Record once, resubmit.
- Perf finding: barriers are the whole cost (~0.9 us CPU each on NVIDIA Linux). Per-colour kernels must be FUSED (fused-pass projection 0.88x of Warp CUDA graph = pass; unfused 1.66x = fail). Windows submit CPU ~70x cheaper than Linux NVIDIA. Run bench: slang-render.yml target=runpod|obelisk, cmd=src/orrunfx/simkit/bench_replay.py.
- Built: bit-exact rand/noise vs Warp, scatter (int64 fixed-point), scan + radix sort, hash grid, LBVH, brick sampling (shared brick_read.slang). Dispatch past 65535 groups = rows (y); kernels must index via grid.slang thread_flat.
- Gotchas: never pass null device addresses (lavapipe select derefs); nested pointer structs in push constants fault on lavapipe (pass struct pointers); Vulkan loader ignores VK_DRIVER_FILES in elevated processes (hosted Windows registers lavapipe in HKLM). "worker crashed" in CI = pytest-timeout (faulthandler_timeout=570 now prints stack). The "no barriers" storm variant device-loses: floor test only, not a real path.
- Local dev: uv py3.12 venv with slangpy 0.43.1, apt mesa-vulkan-drivers, PYTHONPATH=src.
- Next: phase 5a cloth must keep fusion gate; see sims-off-warp.


---
<!-- memory/sims-gas-flow-maps.md -->
---
name: sims-gas-flow-maps
description: Leapfrog Flow Maps for gas on simkit (phase C): PR 512 blocked on a CI memory kill
---
- Status: PR 512 open, branch claude/project-thread-1r2x6v, auto-merge OFF (paused). Owner approved shots and decided: ship flow maps OPT-IN, default stays maccormack, stability fixed in a later phase.
- Built: gas.slang gas_fm_pull/gas_fm_change, vk.py _step_flow_map (leapfrog midpoints, RK4 maps, clamped BFECC), gas/ring_gate.py (Saffman 0.558), plume_gate --turbulence sweep/--full dx 0.012; docs/PYRO.md failure table. Node param/Gas Domain v4 removed: flow maps only via GasDomain.velocity_advection / GasSettings (scripts, gates). MAX_SUBSTEPS 64 cap; steps split past FM_COURANT 1.5.
- KEY: impulse T^T u0 differs from velocity by grad(|u|^2/2) that projection cannot remove at open sides; fix = add h T^T J^T u at RK midpoint; clamp B-spline reads to domain.
- 4090 results: ring speed PASS (FM 0.968 vs 0.963); leapfrog FM 2 passes at R/dx 24 (cores fatten 0.19R->0.36R; steps=12/no clamp don't help); fine-grid plume (dx .012) blows up with VkResult -2 OOM even at dt .01 = not Courant. FM keeps ~30 extra fields (memory heavy). Flow maps need Courant < ~1.5.
- BLOCKER: merge queue kills "ubuntu part 2" runner at ~89% (~15 min) only for this PR, 4 times (shutdown signal, likely OOM). Same bases pass elsewhere. Ruled out locally: slang compile, test_ring_gate, test_flow_map, test_plume_gate. Part 2 includes tests/stress/test_ui_monkey.py.
- Next: add a `free -m` memory-log loop step to that CI job, or run part-2 modules plus new tests with -n 4 locally; then re-enable auto-merge. Later phase: fine-grid plume stability and core fattening (research first), plume C_W fix.


---
<!-- memory/sims-gas-volume.md -->
---
name: sims-gas-volume
description: Smoke as a volume on simkit (gas port, LES, look); merged; open plume C_W gap
---
- Status: merged (PR 507). Code: gas/vk.py + simkit/shaders/gas.slang (Warp kept as twin; no-Vulkan machines fall back to the Warp twin without subgrid), app/vk/gas_volume.py + shaders/gas_view.slang, GasDomain.engine, FORMAT 11 (_v10_to_v11 -> warp), Gas Domain v3 / Pyro Preset v3 = simkit.
- Done: Deardorff LES (v3 default), Source.heat_release + inflow_turbulence 0.3, gas/plume_gate.py (CI quick gate tests/gas/test_plume_gate.py; 4090 script plume_gate_gpu.py), GasDomain.look smoke|soot, ground bounce, fire glow, cast shadow. Brief + verdict: judges/2026-12-17/smoke-volume/VERDICT.md.
- Open measured gap (4090, D*/dx 9.9): spread 0.149 (+24%), C_T 21.5 (-16%), FAIL C_W 0.71 (-31%), w slope -0.12. Inflow turbulence 0.3 was tuned at D*/dx 5 and over-mixes at finer grid; use dx 0.012; centreline w (3x3 max) measure may bias low. Handed to the flow-maps thread (sims-gas-flow-maps).
- Gotchas: closed=63 + wind has no solution (never test). Qt tests need QT_QPA_PLATFORM=offscreen. test_layering: only promoted modules (app/vk/rendered.py) may import orrunrender. v2 -> v3 upgrade turns on deardorff.
- Owner rule: smoke is a volume, never a surface (sims-look-rules).


---
<!-- memory/sims-leads-2026-12-16.md -->
---
name: sims-leads-2026-12-16
description: Verdicts on external tools and add-ons researched as sim/tech leads (research only)
---
- ML Motion Inbetweener: code GPLv3, weights CC BY-NC 4.0, trained on non-commercial LAFAN1. Can't ship. Own version would need training on commercial-OK mocap; park until a keyframe animation workflow exists.
- RenderMan 28 XPU: closed and paid, not adoptable (free tools only). Use as a renderer parity bar (native splats, light tree for millions of lights, GPU denoiser, checkpoint resume, volume memory).
- Insydium NeXus 2026.1: paid competitor bar (nxMPM multi-material, unified cloth/soft/rigid, FLIP). Dimforge Nexus (Rust, rigid + sparse MPM, MIT/Apache): rejected as engine; usable as reference code. NEXUS paper arXiv 2606.15015 (no code): no fit.
- MPM: built (see sims-mpm). Mixed MPM (Daviet SIGGRAPH 2026) lives in Newton (Warp); needs a Slang port, own phase.
- Carnage Grains (GPL, CUDA/Windows only, XPBD grains): physically behind our MPM. Ideas taken: per-grain varied bond strength for chunky breakup (Stomakhin 2013 sec 10 stiffness noise), finer render grains on cached sims (done), glue strands that tear.
- LITHI (procedural rocks, GPL): not sims; parked idea for field modelling. MatPlus (layer painting, smart masks): skip; idea = SDF-derived masks in materials.
- Nothing here is scheduled; revisit only if the owner raises it.


---
<!-- memory/sims-look-rules.md -->
---
name: sims-look-rules
description: Owner's standing rules for how simulated materials are rendered and how sim work is briefed
---
- Render each material as what it is. Granular (sand, snow) = visible grains per sim particle (Newton sample/update_render_grains style), skin only as underlay. Smoke/fire = volume, never a surface. Liquids = surface. Don't render granular/gas sims as solid liquid-like skins.
- Mixed (sand in water): sediment is carried and separated by the flow and the water looks turbid where it carries sand. Coupling + look item for a later phase; not started.
- Research first: before building any material/solver, survey best published models, measured parameters/validation data and open-source code, write a short brief with a pick, get the owner's go, then build. Take equations and validation data from papers/codes and write our own Slang code (reference code licence doesn't matter for reading). Don't start from a classic model when a better one exists.
- Reference sims worth examining: Newton MPM examples, Taichi Elements, Genesis, Nexus (Dimforge, MIT/Apache); DEM (LIGGGHTS, Yade) for grain look.
- Owner wants "nail the little-particles look" for granular materials.
- Future track (not started): scenes with multiple coupled sim types (snow/sand/mud + water, cloth, rigid, smoke); offer a research-first thread when sims work frees up.
- Process rules: one GPU; batch shot changes into one run; judge rounds in judges/<date>/.


---
<!-- memory/sims-mpm.md -->
---
name: sims-mpm
description: MPM Lite (sand, snow, mud, jelly) on Slang; merged; design, gates, look follow-ups
---
- Status: merged (PR 467). Docs: docs/MPM.md (user doc + gates). Code: simkit/shaders/mpm.slang, svd3.slang, mpm_surface.slang; orrunfx/mpm/{core,materials,surface,grains}.py; solvers/mpm.py; Add > Sand, Snow and Mud.
- Design: MLS-MPM + APIC, quadratic B-splines, sparse 4^3 blocks, fixed-point int64 P2G (repeatable), one recorded call per frame; pool overflow -> restore, double, redo. Materials: jelly, snow, sand (Klar DP), mud (Herschel-Bulkley). Snow later replaced by Cam-Clay (sims-snow).
- Surfaces: bricks built on GPU in Slang (same BrickStore format), Yu-Turk anisotropy. Sand renders as visible grains (16/particle, radius 0.15 sp, 8M cap), paler sand colour per owner.
- Gates tests/mpm/test_physics.py (~5 min lavapipe): free fall, collapse runout 0.74 vs 1.24 Lube (rate-independent DP limit; mu(I) is the fix if shots need it), mud slump, footprints, bit-identical checkpoint resume.
- Perf (4090): sand 0.37 ms/substep @125k, 8.8 ms @4M.
- Gotchas: checkpoint walker must skip orrunfx.simkit; alloc sizes live in SimpleNamespace; nn-distance bad compaction metric; seeding on a lattice shows rings (seed random in cell); Windows offscreen Qt draws text as boxes (capture only).
- Open follow-ups: mud surface texture and sharp fold creases (owner: can wait); GL viewport drawing not done; Mixed MPM (stiff) = own phase; sand-in-water coupling (see sims-look-rules).


---
<!-- memory/sims-off-warp.md -->
---
name: sims-off-warp
description: Plan and decisions for moving all sims off Warp/Newton onto Slang compute (simkit)
---
- Decision: all sims go to Slang compute (SlangPy/Vulkan), GPU route (not Rapier CPU). Plan: sims/off-warp/PLAN.md; brief: sims/off-warp/BRIEF-phase0.md; judge verdict: judges/2026-12-15/sims-off-warp/VERDICT.md (4/4 option A, 15-18 agent days).
- Phases 0 (simkit) .. 7 (remove deps). Warp path stays as reference twin until each phase's gates pass. Phase 0 and MPM, gas phases are done (see simkit-phase0, sims-mpm, sims-gas-*).
- Newton is used only in cloth_vbd (SolverVBD, CollisionPipeline, graph_coloring), rigid_newton/statics (XPBD), audio/events, cloth_nedo adapter. Plan: port Newton VBD (cloth + rigid ALM) to Slang, drop XPBD. ZOZO has its own CUDA, NeDO uses torch.
- Facts: ~132 wp.kernel + 81 wp.func in 64 files, no autodiff. Missed by first survey: packages/splatchar (42 Warp kernels), metal_shell, character, liveflesh.
- Rules: new/changed sims ship as new node versions (CLAUDE.md); old Warp sim nodes migrate and re-sim at phase 7 (owner must approve that retired-backend step when reached). Drop the Slang-CUDA fallback idea.
- Warp-in-renderer already removed (film thread). Sims on Warp/Newton out of process are not temporary tech.
- Next: remaining Warp sims (cloth VBD+rigid, SPH, others) per PLAN.md phase order; fuse per-colour passes in phase 5a (gated by simkit bench_replay).


---
<!-- memory/sims-snow.md -->
---
name: sims-snow
description: Snow on Cam-Clay (MPM): PR 490 status, model, look decisions, next steps
---
- Status: PR 490 open, branch claude/project-thread-x0ibpl, auto-merge OFF, waits on owner OK. Main was merged in (core/snapshot.py moved). Queued shot run via slang-render (cmd src/orrunfx/app/mpm_shot_gpu.py); decode MPM_SHOT chunks from the job log (base64 jpg) to view.
- Model: NACC Cam-Clay (Gaume 2018) on Hencky; dense side = consistency-condition return (Gaume's tip projection made powder liquid); loose side = min(ellipse, MC line) so snow heaps; cohesion softens/heals; E from density. Presets powder_snow 100 kg/m3, packed_snow 350. MPM Body v2 (v1 keeps Stomakhin; test scene format10-mpm-snow-v1).
- Gates tests/mpm/test_snow.py (~6 min lavapipe). Known unmet: 1 m drop gives 2 pieces + crumbs, not >=5 clumps.
- Look: owner wants visible ice grains on both snows (grains everywhere, 16/particle, skin radius 0.5-0.6 under them), not smooth skin. Glints: GLINT_GAIN 8, one GGX facet per 4 px cell. Skin kernel picked 3 sp / 1.5 out (2 sp gave 8.5% pits; 4/2 read as melted wax). Powder friction 33 deg + 7 cm scatter (ground friction was not the cause of low flank angle).
- Don't retry: power-1 crack band (half-cell 4x tougher; use 0.4); grains only on broken snow (read as smooth).
- Owner rule: one GPU; batch several changes per shot run, measure locally first.
- Next: show owner shots, update PR 490 body, get merge OK. Open: skin contour ripples (try per-particle radius jitter in mpm_surface.slang). Clumps idea (Voronoi weak faces, materials.clump_faces): a 1 m drop crushes ~2/3 of block first, so weak faces alone give 2-3 pieces; needs crush look. Not pushed; restart from this note.


---
<!-- memory/slang-film.md -->
---
name: slang-film
description: FR6 film mode on Slang (FilmRenderer): design rules, gotchas, state; Warp removed from rendering
---
- Status: film mode, Warp-render removal, Warp-out-of-app (mesh queries, hair growth, fur on Slang) all merged. Warp remains only in simulations.
- Design: film.slang entry with feature variants via #define; helpers in spectral/sss/lights.slang; scene data only in SceneRes (res.slang); scene.scene_query runs scene + hero bands as tasks. Mesh queries: GPU simkit BVH > Rust core MeshBvh > numpy.
- KEY RULE: drivers inline every call site; keep ONE RayQuery/brick-walk call site (15 MB -> 1.9 MB SPIR-V). Keep ONE MLP/decode site likewise.
- Gotchas:
  - Heavy film-only features in shared modules (e.g. relief) slowed every program 13x; gate with link-time `extern static const bool` (FIELD_RELIEF) that rt.slang exports false.
  - SlangPy keeps every Device alive until close(): close what you create (leaked ~600 MB each).
  - Lavapipe: data-dependent loop exits with diverged lanes crash; big shared-vertex triangle BLAS crashes (compact verts); triangles ignore tmin (move ray origin, not t_min).
  - Windows TDR: submit film dispatches in slices (~0.2-0.5 s, ORRUNRENDER_SLICE_MS), never one big command buffer.
  - Squash-merged base gives add/add conflicts: resolve with git merge-file against old base.
  - Dispatch pod/Obelisk runs with checkout_ref = FULL sha; pushes to a branch trigger a slang-render run defaulting to Obelisk (cancel if GPU is held).
- Next (no thread): nothing open in film core; hair/shells landed (see film-hair-shells).
- Pointers: orrunrender/slang/ (film.py, film.slang, scene.slang), tests/test_slang.py, tests/data/warp_ref (frozen Warp goldens), tools/slang/.


---
<!-- memory/slang-fr1-port.md -->
---
name: slang-fr1-port
description: FR1 path-tracer core on Slang (Vulkan host via SlangPy); state, decisions, gotchas
---
- Status: DONE and merged (core, app integration, device-loss handling, Windows lavapipe fallback). No open PR.
- Decisions: stay on SlangPy for the Vulkan host (no Rust/ash). Ship Vulkan only; D3D12/Metal = compile-check in CI. Software fallback = Mesa lavapipe; same code must pass correctness there. One portable source.
- Measured: Vulkan FLIP = Warp noise floor on all FR1-3 cases; 10k instances ~128x Warp, 1 object ~75x; cold compile 4-6 s, warm ~1 s; Qt 1080p Vulkan surface 4.1 ms/frame.
- Real TDR verified: wait() raises nothing; next render_picture detects loss, rebuilds device, same image in ~1.6 s.
- Gotchas:
  - Slang optimiser miscompiled ix_find with early returns in loops once inlined.
  - Warp-reference bench sections (flip, speed) cannot run on a cold RunPod pod (NVRTC OOM, exit 137): pods = Slang-only checks; Warp-ref gates run on Obelisk. Warp cold compile is ~1 h per variant; refs are cached in $RUNNER_TOOL_CACHE/orrun-slang-refs.
  - Frozen app needs collect_all("slangpy"), slang-glslang lib in _internal root, *.slang files, orrunrender as .py + data/.
  - D3D12 Qt surface still fails (not shipped).
- Next: when slangpy ships in product, add components.toml entry + docs/COMPONENTS.md row (Apache-2.0, ~84 MB wheel). Check packaging/orrunfx.spec includes slangpy.
- Pointers: experimental/orrun-render/src/orrunrender/slang/, tools/slang/ (bench.py, gate.py, device_loss.py), .github/workflows/slang-render.yml (dispatch: ref main, target=obelisk|runpod, checkout_ref=FULL sha, cmd=, only=).


---
<!-- memory/slang-hair-bodies.md -->
---
name: slang-hair-bodies
description: Slang port of FR8 strands and FR9 shell-map posed bodies in the real-time core; MERGED
---
- Status: MERGED (FR1 core path). Film-mode port was done later (see film-hair-shells). Nothing open.
- Design: strands.slang = round-cone pieces as procedural AABBs in own TLAS g_hair_tlas; hair.slang line-for-line port of hair.py (same PCG streams). Shell-carried instances in g_tlas under MASK_SHELL (plain = 0x01); posed tets one BLAS per shell under g_shell_tlas, nested ray query per candidate tet. SlangRenderer.pose_shell rebuilds maps + shell BLAS. Scale-aware offsets: InstInfo eps + per-instance tmin. Instance id = CandidateInstanceID() & 0xFFFFF.
- Verified: lavapipe vs Warp CPU same seed <1% px differ (posed finger max 3e-7). 4090 Vulkan: groom 20k 1080p 28.3 ms/spp, posed finger 5.7 ms/spp; gates groom >= 5x, posed >= 2x Warp.
- Gotchas: Warp-reference sections cannot run on cold pods (NVRTC OOM), use Obelisk; renderer-tests split into 2 matrix parts (30 min each).
- Pointers: orrunrender/slang/strands.slang, hair.slang, field.slang; orrunrender/bench/slang_scenes.py; tools/slang/pod_fr8_fr9.py.


---
<!-- memory/slang-viewport.md -->
---
name: slang-viewport
description: Real-time Slang/Vulkan viewport (FR4+FR5) and Qt Vulkan surface; code map, gotchas, runner facts
---
- Status: merged (viewport, GPU glass/text, Vulkan Qt surface, real-click gate on obelisk-2 desktop runner). No open PR.
- Code: orrunrender/slang/ rt.slang, rt_update.slang, post.slang, realtime.py, viewport.py; app side src/orrunfx/app/vk/ (surface.py, chrome.py, glass.py/.slang, text.py/.slang, raster.py, film.py, rendered.py, viewport.py). FR5 masks: 0x01 level 0, 0x02 shells, 1<<(1+l) coarse; instance_id = inst | level<<20.
- Measured (4090): glass 0.06 ms warm, Rendered 1080p ~2.5-4.4 ms, lit scene higher.
- Gotchas:
  - Calling C++ update() on Stage parts each frame causes recapture loops.
  - Native swapchain HWND swallowed real mouse input; fix is WM_NCHITTEST -> HTTRANSPARENT.
  - Obelisk runners as services have no desktop; real-input gate runs on obelisk-2 as a logon-session task (packaging/runners/desktop-runner.ps1). Service runner cannot open app windows.
  - Live job guard on the PC is in the user's runner folder, not Program Files; owner chose to leave it.
  - Scheduled watchdog restarts stopped runners; disable the service to keep one off.
  - New files start at 0 in the ty ratchet; QTimer.singleShot needs a context object.
- Next: Sculpt thread's sculpt_bricks hook (layer_node_id, BrickGen, dirty Morton keys) -> partial atlas uploads. vk-viewport foreground click failure = issue 521 (not ours).
- Pointers: tests/app/vk_gate.py, .github/workflows/vk-viewport.yml (dispatch inputs script=, checkout_ref=).


---
<!-- memory/speed-vs-testing-round.md -->
---
name: speed-vs-testing-round
description: Verdict on skipping tests vs CI speed; what was built (PRs 465, 472); read before CI speed work
---
- Verdict 5/5 judges (judges/2026-12-16/speed-vs-testing/VERDICT.md): skipping tests is NOT worth it. GPU gates are already not required on PRs. Measured: PR tier ~11 min, queue ~21 min, median open->merged ~2 h; slow PRs were threads iterating on 4090 gates.
- Built and merged: doctor queue quarantine (test failing in 2+ queue candidates), doctor reroute of jobs stuck on an offline Obelisk (GH_RUNNER_PAT in ci-doctor.yml; re-run picks go to a pod), slang-render target auto, `gpu / <check>` commit statuses (PR 465); gpu-tests split into 3/2/1 parts (orrunfx.cloud.gpu_plan, pod_guard --need) with PRs running only affected GPU tests (PR 472; part 3 is longest because ZOZO+NeDO run there).
- Held, not built: impact-selected queue, auto-revert bot.
- Cheaper GPUs not used: speed budgets and 24 GB tests are tuned on a 4090; gpu-tests take 40-50 min there, so slower cards overrun the 60-min pod / 75-min job limits. RunPod lists no 4080/5080. (A 4080 PC runner later joined: see moonhome-runner.)
- Gotchas: pushing to a PR in the merge queue is silently refused (non-fast-forward); a dequeued PR keeps its old head, check `git ls-remote`. Pods can't use actions/cache (no zstd); durations map comes as an artifact. Run tests/components too (new urllib module must be listed under [network] in components.toml).
- Open: flaky ZOZO coat-in-shirt layer test (79.2% vs 80% bar, issue 473).


---
<!-- memory/stack-round-2026-12-15.md -->
---
name: stack-round-2026-12-15
description: Tech-stack decisions (Qt shell, Slang/Vulkan, Rust brick core, no Mojo) and GPU UI direction
---
- Files: judges/2026-12-15/stack/ (VERDICT.md, APP_IMPACT.md, TEMP_TECH.md, glass-look/, gpu-ui/, node-editor-scale/ SUMMARYs).
- Keep: Python + PySide6 shell, Python + MCP API. Mojo not now (no native Windows); re-check when native Windows ships. Don't re-raise dropping Qt unless gpu-ui SUMMARY triggers fire (drop-Qt costs 70-130 agent days).
- Renderer/viewport: Slang + Vulkan only shipping API (D3D12 compile-check only); SlangPy is the Vulkan host (no Rust/ash); software fallback = LAVAPIPE. rc.1 holds for the Slang renderer. Stop new Warp renderer features and Warp render AOT kernels; Warp render path frozen as oracle. No CUDA-Vulkan interop (sims out of process). Sims on Warp/Newton are being moved to Slang (sims-off-warp).
- Brick core in Rust (done); one brick layout spec; CoW brick generations in undo; one render_to_image replacing grabFramebuffer duck tests; overlays drawn in the Vulkan pass.
- UI: Qt shell + GPU canvases (node editor first, only if Qt zoom <30 fps at 10k nodes after the ~4-5 day Qt fixes; re-measure on Obelisk). In-view glass drawn in the Vulkan pass; GPU text = hinted glyph atlas. Qt reskin shipped (gamma-qt-reskin).
- Owner rule: no weeks-long spikes; cost plans in agent hours/days. Neural bricks (U5) parked.


---
<!-- memory/surface-textures-app.md -->
---
name: surface-textures-app
description: Surface tiles + neural texture tier in the app's Rendered view; Field Import node; MERGED
---
- Status: MERGED (import node, tiles in Rendered, shell-mode open meshes, textures pref, vk-viewport script=textures). Nothing open.
- Finding: app fields bake shape only; textured stores come only from glTF import (unified.materials.import_parts) and character skin stores. "Lit" is the raster film pass, not Slang.
- Code: core/import_nodes.py (Field Import node, cache ORRUNFX_IMPORT_CACHE_DIR, meshes.npz -> exact mesh distance; view bake 73 s -> 2 s), File > Import Textured Prop, vk/rendered.py (tiles, Principled, NtcBaker). NTC bake runs in a SUBPROCESS (`python -m orrunfx.app --ntcbake`): SlangPy holds the GIL, a thread froze the window. Prefs viewport.textures / texture_budget.
- Measured 4090: full 4.15 / neural 5.36 ms/frame 1080p; texels 113 MB vs model 7.1 MB; neural vs full 50 dB frame. Pods were slow at times; obelisk-2 desktop runner showed no regression (full 4.65, neural 5.92, plain 2.41 ms).
- Open meshes (helmet visor/neck): winding sign drops layered pieces; chosen SHELL = |d| - 1.25 bake cells (sdf_native.BAKE_CELL): 0% phantom. Don't retry pseudonormal sign or import-store view bake (10.9% off at L2).
- Next: tiles through cuts/blends; tiles in Lit (raster); import store coarse levels still pseudonormal; booleans on textured imports fall back to display colour.
- Pointers: tests/core/test_field_import.py, tests/app/test_vk_textures.py, tests/app/textures_shots.py.


---
<!-- memory/ui-monkey-main.md -->
---
name: ui-monkey-main
description: UI monkey (tests/stress/test_ui_monkey.py) hang diagnosis and past fixes; main green
---
- Status: resolved; ui-stress on main green (Windows + Ubuntu 39/39; Ubuntu ~86 of the 120-min job limit).
- Cause of "Window never idle in 600 s": every edit killed and restarted the sim process (3-13 s). Fix: SimProcess.load/unload reuse the running process (0.04 s). Also: Outliner lists Field Colliders and Hair; monkey drags only drawn sockets; MainWindow._on_done refreshes the node editor for FIELD_COMMANDS (FIELD_READS in fields/commands.py).
- Diagnose hangs: ORRUNFX_LIVESIM_STACKS=240 (monkey sets it) dumps sim-process stacks per long request and the failure prints the sim log. No stack = child idle, time went elsewhere.
- Monkey is timing dependent: the same seed may not reproduce on the same commit; local repro needs -n 4 contention (single seeds pass alone). Full 30 seeds -n 4 ~20 min.
- Gotcha: the monkey picks parameter values like "Air motion: flow_map", which can balloon memory and OOM the runner (see sims-gas-flow-maps). New UI actions must also go into the monkey (CLAUDE.md).
- Local env: venv with PIP_CONSTRAINT from `uv export`, apt libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3.


---
<!-- memory/unified-field.md -->
---
name: unified-field
description: Unified material field (bricks) track U0-U2: measured targets, colour method, format decisions
---
- Done and merged: U0 baseline (PR 330, docs/UNIFIED_FIELD.md, docs/unified/u0/), U1 brick store (PR 354), U2 views (PR 397). U3+ need the owner's go.
- Targets: static surface brick 8^3, <= 1.5 KB memory, <= 3.5 KB disk with LOD. Hard 512: 692 B/brick memory, 902 disk (materials 2x finer 1,160/1,548). U2 views 2.7 us/splat, pose 0.3 us.
- Colour: flat 4x4 tiles per brick/facing (not per voxel), least-squares bake + BC7 (0.75 texel full quality); beats a same-size re-bake (SciFi helmet 43.8 dB, 7.6 vs 12.6 MB). PBR: roughness+metal BC5, occlusion BC4, normals BC5; ORM as one BC7 loses 3 dB. Patch atlas/VQ and coarse+residual lose. Test props Khronos SciFiHelmet/FlightHelmet (CC0, not in repo); DamagedHelmet is partly NC, don't use.
- Edge data per brick: level-0 edge cells (L0.edge_cell.u32 + L0.edge_planes.u8, 3 planes each), find_edges from source gradient; off for mesh import. 3 planes can't hold a ~1-cell groove or rib (~20 deg normals).
- Owner decisions: splats are import/export ONLY (no viewport/fallback/storage/LOD work); renderer must be real-time and film-quality; Rust brick core first (no new numpy brick loops). CHANGES.md is generated; decisions go in docs/handoff/decisions/*.md.
- Gotchas: Flight Helmet materials harness OOMs a 16 GB box if run alongside other jobs; native core in a cloud session needs `maturin build` + pip install the wheel. Golden store: tests/data/unified/golden-bricks.
- Pointers: docs/BRICK_LAYOUT.md, docs/BRICK_EDITS.md; related notes rust-brick-core, edge-cells.


---
<!-- memory/viewport-bricks.md -->
---
name: viewport-bricks
description: Viewport draws all modes from brick stores (no mesh preview); merged GL work and the move to Slang/Vulkan
---
- Done (PR 405 merged, last GL work): field_nodes.view_bricks bakes a U1 store (quick 96 cells, no edges, for drags; full 256 + edges on brick_jobs thread ~3 s); app/gl_field.py packs 9^3 u8 apron slots, per-level index, edge records; one shader for Solid/Wire/X-ray/Lit. Mesher is for export only. Rendered mode = Warp/Slang viewport via register_renderer.
- Owner decisions: no mesh preview anywhere; viewport moves to Slang on Vulkan before rc.1 (don't extend soft_gl.py; skip the GLSL page-table switch); no-GPU fallback = Mesa lavapipe; software dots viewport retires when the Vulkan view lands. Windows GL fallback = component mesa-llvmpipe (mesa-dist-win, bundled, loaded by full path + QT_OPENGL_DLL); its .7z is BCJ2, so py7zr fails and the 7-Zip program is the fallback (see components.toml and docs/COMPONENTS.md).
- Known gaps: Solid lost per-part Field Material colours and Inside rings; slight normal noise with cavity on 8-bit bricks; near-miss AA needs solid past the closest pass.
- Gotcha: CI sets QT_QPA_PLATFORM=offscreen (no GL), so GL subprocess tests need "windows".
- Next: Vulkan/Slang viewport per judges/2026-12-15/stack/APP_IMPACT.md; layout spec docs/BRICK_LAYOUT.md (ix_find, edge records) if a GLSL switch is ever wanted.
