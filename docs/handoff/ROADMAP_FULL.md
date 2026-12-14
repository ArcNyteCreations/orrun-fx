# Orrun FX: full roadmap, every track (as of Sunday Dec 13, 2026, 10:30 PM Pacific)

This picks up where `docs/handoff/TRACKS.md` (written 9:40 AM Pacific Dec 13) stops. It covers **every** track,
including the ones that were paused, frozen or queued and were missing from the handoff (Orrun Render's full
plan, Paint, the AI painter, neural cloth, sound, Preferences, characters, liquids, storm/space, the Windows app,
the agent track). What has to happen before a pre-release candidate is in the companion file
[PRE_RELEASE.md](PRE_RELEASE.md).

No dates or effort estimates appear here on purpose (owner's rule): options are judged on merit, not effort.
Times are Pacific. "Owner" = Tora (GitHub `ToraEch`).

Live state always wins over this file:
`gh api "repos/ToraEch/orrun-fx/pulls?state=open"` and `gh api "repos/ToraEch/orrun-fx/issues?state=open"`.

---

## 0. North star and standing direction

- **Bar:** better than Houdini for simulation, better than Marvelous Designer for garments. Quality wins over speed.
- **Bold is the north star:** don't follow already-trodden paths unless it's the only way.
- **Blender is for compositing only.** Everything else (modeling, sculpting, rigging, animation, hair, painting,
  sims) lives in Orrun FX. Cycles stays the final renderer and CI reference until Orrun Render is promoted.
- **Future-proof for huge scenes:** ~10 billion splats/polys in one sim ("living town" benchmark: a whole town,
  live sims, a rigged character interacting). Out-of-core/streaming everywhere, crash isolation, autosave and
  checkpoints so no one loses hours of work. Known limits today: Warp 2.1B array cap, sim cache is RAM-only,
  184 B per splat on the renderer device.
- **AI helps, never forced:** default role is setup, checks and busywork; full generation only when asked.
- **Stage is the only UI.** Classic is removed; every Classic feature must stay reachable in Stage.
- **Only free tools;** every outside tool/model goes in `components.toml` + `docs/COMPONENTS.md`.
- Tools inside Orrun FX get no product names, only their window name ("Paint", "Groom", ...).

---

## 1. Open PRs right now (Dec 13, 10:30 PM)

| PR | Track | What | Note |
|---|---|---|---|
| 344 | Review backlog phase 4 | Crash-safe writes (B15-B19 area) | ready, auto-merge |
| 343 | Compiled core / security | `cache_read` fuzz target through `CacheReader::read` (B10 follow-up) | |
| 340 | UI design | Gamma phase 2 layout (glass Ls, frameless view, icon legs at 1366) | phase 1 (PR 333) merged |
| 307 | Rig | A8 part 3: USD skeletal animation in, follow-through for tails and wings, quick long clips | handoff in project files `anatomical-rig/handoff/a8-3-handoff.md` |
| 324 | CI (Dependabot) | Bump 11 GitHub Actions | review: actions are pinned by SHA since PR 316 |

Open CI issues: **#259 "CI broken on main"** (gpu-tests: `test_folds::test_a_panel_folds_up_along_its_fold_line`
on ZOZO CUDA = #221; ui-stress: several `test_ui_monkey` seeds on Windows and Ubuntu), **#221** ZOZO CUDA fold
reads 1.053 vs limit 1.06 (CPU 1.071), and 14 open `flaky` quarantine issues (#124, 134, 159, 166, 167, 205,
239, 251, 269, 275, 292, 296, 308, 331, 345).

---

## 2. Tracks

Status words: **Done** (all planned phases merged), **Active**, **Paused** (stopped by the owner, resumable),
**Frozen**, **Queued** (approved, not started), **Proposed** (design only, not approved).

### 2.1 Orrun Render (own splat + polygon path tracer) - Active, isolated

Code `experimental/orrun-render/` (package `orrunrender`), handoff notes `docs/handoff/notes/renderer-*.md`.
Design doc (owner's Claude doc): https://claude.ai/artifact/Mn8kL1bkNykU59k4HSRrd1. Ideas report:
https://claude.ai/artifact/2nFeQz63XBsTtAzKgYzFxw.

**Isolation rule (owner):** stays separate until it proves itself. Own package, own `renderer-*` workflows
path-filtered to its folder, nothing in the app imports it, thread titles start "Renderer:". Phase PRs
auto-merge (squash) on green. Benches: label `renderer-bench` runs on the 4090 or a RunPod pod. Never compare
bench times across machines (the PC is ~2x slower than pods; pods vary ~10%).

**Ten measurable targets** (design doc): furnace <= 0.5%; FLIP <= 0.03 vs Cycles on mesh scenes; 2/3 of
Cycles' relMSE at 60 s; SSS on splats within dE 2 of a mesh random-walk reference; spectral dE <= 1; hero scene
fits 24 GB with 8 GB spare; owner's blind A/B wins 2 of 3 (owner's vote wins over the automatic score).

**Original phases (offline):**
| Phase | What | State |
|---|---|---|
| R0+R1 | Bench harness; hybrid core (Warp mesh BVH + Gaussian BVH, stochastic splat hits, NEE+MIS) | Done (PR 69). FLIP Cornell 0.029, hybrid 0.010 vs Cycles |
| R2 | Spectral (4 hero wavelengths, own Jakob-Hanika fit), ACEScg; Mitsuba 3 as reference | Done (PR 84). Tungsten chart dE 0.11/0.25 vs Mitsuba (Cycles RGB 2.87/8.73) |
| R3 | Random-walk SSS through splats (closed one-sided shells) | Done (PR 93). Skin splat dE 1.55 PASS |
| R4 | Skin / hair / cloth materials | Done in parts: biophysical skin N1 (PR 135), hair BSDF (Huang 2022 near-field, PR 191), Principled v2 + look/ adapter + cloth surfel reader (in PR 228), Glossy/Transmission passes (PR 288) |
| R5 | OIDN denoise | Replaced by own viewport denoiser N6 (PR 258) |
| R6 | GPU guiding + ReSTIR | Partly: Owen-scrambled Sobol N2a (PR 177), light tree N2b (PR 179). Path guiding / ReSTIR not built |
| R7 | Optional OptiX (NVIDIA licence, optional only) | Not started; only if ray cost misses targets |
| R8 | **Hero gate -> owner decides promotion** | Not started |

**Redirect (owner, Dec 12): real-time path tracing so viewport and final are one renderer**, ~1080p 30 fps on
the 4090; Lit viewport mode stays the weak-GPU fallback.
| Phase | What | State |
|---|---|---|
| N0 | Real-time harness | Done (PR 126) |
| N1 | Biophysical spectral skin (melanin/blood per splat) | Done (PR 135), dE 0.12-0.74 vs Mitsuba |
| N2 | Sampler + light tree | Done (PR 177, 179) |
| N3 | Skin-glued light caches (the 1080p30 gate) | Done (N3a-d, PRs 215-243, 254). All cached scenes > 30 fps |
| N4 | Inverse skin from photos (Warp autodiff) | **Not started** |
| N5 | Unbiased neural control variate | **Not started** (measured: cache as per-path control variate gives no gain; don't retry that form) |
| N6 | Viewport denoiser | Done (PR 258) |
| N7 | Cache bias floor | Done (PR 268) |
| N8 | Moving-camera fixes | Done (PR 276) |
| N9 | Young cache paths, view-weighted cache entries | Done (PR 284) |
| N10 | Splat normals on cache paths; frame-0 sky-behind-splat | Done (PR 300). 4090: denoised moving FLIP all 4 scenes pass gate 0.10 **with rays 1** (hybrid 0.085 @ 35 fps); default rays 4 = hybrid 35.7 ms |
| S1 | Stream splat sets bigger than memory from `orrunfx.stream/1` | Done (PR 283) |
| S2 | Splats as chunks, BVH per chunk under a top-level BVH, swap chunks as camera moves | Done (PR 295, fixes 312, 318) |

**Unified field (U4), owner's go Dec 14:** the renderer reads field bricks directly in both modes (real-time
viewport and film-quality finals); splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path. Plan doc
https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7, note `docs/handoff/notes/renderer-field.md`.
| Phase | What | State |
|---|---|---|
| FR0 | CPU reference: brick stand-in on the U1 contract, exact trilinear ray intersection, U0 test data | Done (PR 348) |
| FR1 | Field as a primitive in the Warp path tracer (brick BVH, cell walk, normals, AOVs); FLIP <= 0.03 vs mesh view | This PR. Smooth normals default (beat mesh view on curves); sharp edges visible (hard FLIP 0.029 vs mesh view 0.0008): edge data now in U1 (level-0 edge cells, read in FR3) |
| FR2 | Colour and PBR from BC7 tiles by brick and facing; albedo within 0.5 dB of the store | This PR. Reads equal the store's where the main facing has a tile (97%), fallback order shared with U1; hard facing pick; sRGB filtering, spectral matched to it; first renders (SciFi Helmet via U1) for the judges |
| FR3 | Read U1 stores (golden file from the U1 thread: `tests/data/unified/golden-bricks/`), incl. sharp-edge cells and facing-frame normal tiles | This PR. Golden store read to 2e-8 m; edge planes on CPU and GPU (normal p99 50 -> 8 deg); edge specks fixed; the FR2 weave was the U1 import's distance and normal frame (fixed in U1); Cycles comparison wide/mid pass (FLIP 0.020/0.030), close 0.040 on a one-cell groove |
| FR4 | Light caches glued to brick facings (incl. the N3b skin exit-light cache), denoiser, viewport firefly clamp, filmic display transform (EXR stays linear), motion vectors | Built on branch ck1b53 (PR after FR3): cached field ball 1.04-1.06x of path trace, skin through facings 1.05x |
| FR5 | Viewport straight from bricks (LOD by footprint, dithered; no splat fallback: splats are import/export only, owner Dec 14); 1080p 30 fps on the 4090 | |
| FR6 | Film mode on the field: per-surface skin (six skin parameters as 16-bit brick channels, bake, read; never uniform per material), skin detail from recipe channels as hit-time displacement (baked ~0.05 mm regions for freeze/export/reference), SSS by distance sign on the displaced field, volumes by delta tracking, EXR passes | |
| FR8 | Strand hair primitive hit directly (curve BVH, Huang BSDF), vellus hair; no splat-hair path (owner Dec 14) | |
| FR9 | Posed and simulated bodies: rest-space store traced through a posed prism-tet shell (shell maps), blended deformation-gradient normals, rest-space SSS and caches, shell motion vectors | |
| FR7 | = R8 hero gate plus the finger macro gate (photoreal close-up with vellus hair, vs a photo and Mitsuba 3); runs after FR8 and FR9; owner decides promotion | |

**Open work, in order:**
1. Make `rays 1` the default (all four scenes pass the moving gate with it).
2. **S2b:** kernels read compact 20-byte splat records; sparse hair/skin/SSS side tables; light cache on
   swapped chunks; read the `hair/` sub-stream. (Dropped: splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path. Was held by the unified-field hold list: no splat-only renderer
   features after S2: U1 is approved and the renderer moves to reading the field; S2b is core streaming, check
   with the owner.)
3. N10 leftovers: mixed pixels (wall under sheet edge) reproject with wall depth; wall/sky edge aliasing; dark
   speckles on cached splat sphere; Cornell two-sided-light gap speckles (ideas: treat gap exit as virtual light,
   or path-guide cache update rays; clamping was measured and biases -4 to -7%).
4. Open since R3: skin mesh G/B +1.2/+2.6% vs Cycles, unexplained.
5. Still-camera hand-over: cached still is slower to FLIP 0.05 than plain (skin 9.9 s vs 4.8 s).
6. N4 inverse skin, N5 neural control variate, R6 path guiding/ReSTIR, R8 hero gate + owner's blind A/B.
7. **Queued, start only after Thursday's reset (owner said yes):** Open4DGS importer (multi-camera video -> 4D
   splats; check which parts are MIT vs AGPL before using code) + study its compact per-splat motion format
   (twist + quadratic Bezier) for sim splat caches at 10B scale; adopt OpenUSD `UsdVol.ParticleField` for splat
   import/export there. Don't integrate NVIDIA ovrtx (closed licence).
8. Promotion into the app (owner's call at R8). Until then Cycles via Blender makes finals.

Required output (owner): multilayer OpenEXR, scene-linear (ACEScg or Linear Rec.709, tagged), Blender/Nuke pass
names, Cryptomatte, light groups, splat AOVs; no deep EXR. Built (PR 139, 288).

Don't retry (measured failures): cache as per-path control variate; blend weights from image bias; clamping
cache-update rays; exact Lambert unshadowed light at N3c; removing N3c MIS weight; jittered cache lookup; mean of
ratios view weighting.

### 2.2 Unified material field ("Beyond fields and splats") - U0 done, U1 approved (Dec 14)

Doc `docs/UNIFIED_FIELD.md` + design doc https://claude.ai/artifact/BeJ5ZJMD4xpeUZvkmnwiLU. The collaborator is
investigating this now.
- One adaptive field per object (shape, matter, spectral light, motion) in a sparse tree of 8x8x8-cell bricks,
  read and written by the modeler, every solver and the renderer; splats, quads, particles, strands = views.
- **U0 done** (PR 330; colour test PR 335). Target set from it: static surface brick with every channel <= 1.5 KB
  in memory (3 B/voxel), <= 3.5 KB on disk with LOD, views under 6 us a splat on 4 CPUs. Colour = flat layer of
  4x4 tiles per brick and facing, not per voxel.
- **Colour quality (PR 347):** least-squares bake + BC7 4x4 tiles + a tile set per object reach a same-size
  texture re-bake at 46-60% of the texture's memory (about 40-100 B a brick). PBR maps measured in U1 (below).
- **U1 approved by the owner Dec 14** ("I'm sold"), with renderer work to support it; each in its own thread.
  Phases U1 brick store on `orrunfx.stream/1`, U2 views from bricks, U3 solvers write back
  (replace FS2/pyro/destruction bridges), U4 renderer reads the field (+ viewport straight from bricks at 30 fps on a
  4090; splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path), U5 neural detail codes (compression only, with a
  no-neural setting), U6 field language (own DSL, Warp first, MLIR later).
- U1 must support instance references (forests), user-defined custom channels (e.g. mana), edits as
  non-destructive layers. **U1 built** (`orrunfx.unified.bricks`): u8 narrow-band distance, levels, BC7/BC5/BC4
  surface tiles, custom channels, layers incl. sculpt offsets, instances (52 B), stream/1 folders (kind
  "bricks"); ~700 B a brick in memory and ~900 B on disk with colour, roughness/metal and normals on U0's
  objects. ORM is not one BC7 tile (1-3 dB lost): roughness + metal BC5, occlusion BC4 when wanted.
  **U2 built** (`orrunfx.unified.views`): splats (for export only), quads, particles, strands from bricks on demand; 2.4-2.7 us a
  splat on 4 CPUs (target 6), posing as a deform view (0.3 us a splat, was 6.4), Field Views node. Nature plan: botany-rule growth (port Infinigen rules, BSD-3), PROSPECT-D leaf optics,
  Poly Haven CC0 scans as gate reference.
- "Physics as compression" test (idea 2) can now run against U0 numbers.
- **Hold list** (still in force with U1 approved; held items move into U2 views and U4 renderer): splat/mesh LOD work in Rust, field modeling
  F5/F7/F8 (F6 can start on U2's quads), new field-solver bridges, splat-only renderer features after S2.

### 2.3 Compiled core (Rust) and streaming - Active (on hold for LOD items)

Docs `docs/NATIVE_CORE.md`, `docs/PERFORMANCE.md`. Rust = small CPU core for measured hot loops and binary
readers/writers, one kernel at a time under a 1.5x gate (round-2 review verdict: no Rust UI, graph, commands,
scene format, MCP or solvers).
- Done: phases 0-5 of the core, disk node cache + crash-safe checkpoints (PRs 190, 265), bake process
  (PR 216), streamed points (279), meshes (281), splats out of core + Rust select (290), splat levels in Rust
  (302), boundary hardening B46/B48-B51/B53/B54 (322).
- Numbers: 10B-scale select 6 ms points / 14 ms mesh; `build_splats` 10M in ~5.7 s, 1.7-2.1 GB peak.
- Splat streaming and splat LOD are not developed further: splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path.
- Open (some on the U1 hold list): `PointLOD.build` per bucket; mesh bucket prep to
  Rust; per-face/point attributes on streamed meshes; GL buffer reuse; frustum aspect in compare mode;
  B52 candidates (VDB read/write, OBJ import) once golden-byte tests exist; B50 abi3 wheels for manylinux and
  macOS arm64 (until then nothing may require the core). PR 343 (fuzz target) open.
- Non-streamed big meshes cost ~2.1 s CPU per GL repaint (vertex normals + thick wires) -> UI thread item.

### 2.4 Field modeling (hard surface SDF in the node graph) - F1-F4b + FS1-FS6 done

Doc `docs/FIELD_MODELING.md`.
- Done: F1 fields in graph, F2 profiles/greebles/lattices, F3 real materials per part, F4/F4b live GPU view +
  BoxCutter-style tools in Stage; FS1 damage, FS2 melt/erosion/pour/acid, FS3 welds/morph/ice/harden, FS4 field
  colliders, FS5 inner structure (PR 289), FS6 growth: rust/ice/frost/moss/crystals (PR 294).
- Planned: **F5** splat output, **F6** clean quads with measured gate (U2 built: starts from its quads and edge planes), **F7** GPU meshing,
  adaptive cells, mesh-to-field, crack fields; **F8** field sculpting (layered sparse clay, tablet pressure,
  sculpt attached relative to base shape). F5/F7/F8 on the U1 hold list.
- Leftovers: growth reading the scene (ice from spray, frost from gas temp, shade from lights), icicles, salt
  crust, GPU live view of > 1 band; rigid bodies vs fields (Newton SDF), ZOZO reading fields, welds from sim
  contacts, moulds that warm up, bars that bend/yield.
- Flaky: #205 (F2 gate), #331 (FS1 gate).

### 2.5 Anatomical rig and animation - Active

Docs `docs/characters/anatomical-rig.md`, `docs/ANIMATION.md`, notes `docs/handoff/notes/rig-*.md`.
- Done: A1-A7 (muscles as rods, ligaments, joint limits, body build limits motion, IK control rig in Stage, Dope
  Sheet, onion skins, pose library, live flesh, scene format 4), A8 parts 1-2 (BVH import, own walking rig,
  retarget to any skeleton, mocap as keys, root track format 5, Pose Lens mapping). 4090 drag 8.7 ms (gate 16).
- **PR 307 open:** A8 part 3 (UsdSkel import, follow-through tails/wings, 60 s clip 27 s -> 3.6 s).
- Next: mapping saved with the character; slide after resampling to scene fps; root row in Dope Sheet /
  hand-keyed root; follow-through on hand-keyed animation; GPU limit checks / retarget IK on GPU; narrow Lens
  clipping. Then **A9 "one body for every solver"** (layered body query: `BodyQuery.query`, `body_query_point`,
  channel `piloerection:<region>`; hair waits on it) and **A10 wounds and lasting damage**.
- Open bugs: knee > 95 deg hamstring/calf flip; heavy-body gate via skin contact. Speed warnings parked (owner).
- Flaky: #269, #308.

### 2.6 Hair, fur, appendages - Done (H1-H8b)

Doc `docs/HAIR.md`. H8 film-density fur (PR 287), H8b Groom verb in Stage + Smooth brush (PR 304, merged
9:53 PM Dec 13).
- Leftovers: smooth strokes aren't cached (cost grows with stroke count); 2M-fibre GPU limit unmeasured;
  hood-on-hair tests flaky (#239, #251, keep main's GPU run red until fixed); A9 body query integration.

### 2.7 Stage UI and visual design - Active

Docs `docs/UI_DESIGN.md`, `docs/WORKSPACES.md`, notes `docs/handoff/notes/stage-ui*.md`. Design system doc
(owner's, private): https://claude.ai/artifact/XSyjprPyxv2pGmhA7iL5V5.
- Done: S0-S6 Stage, Stage-only (PR 223), Bake control, File > Export (PR 286), smoke/fire sequence export
  (PR 299), judge fixes B20-B31/B55-B56 (PR 319), Gamma phase 1 materials (PR 333).
- **PR 340 open:** Gamma phase 2 layout.
- Next: Classic dead-code cleanup (main_window.py ~5.9k lines, B43); "Simulate only what's in view (preview)"
  toggle, off by default (sparse solvers contract); Bake button wiring for sim-process crash toasts (B15);
  pattern bar crowding at 1366; non-streamed big-mesh repaint cost; Sola's opportunities (timeline heat-strip,
  pre-flight cost check, linked Lens/graph highlighting).
- Judges: no routine rounds; a deep round only after a big UI change (Gamma phase 2 counts). Text-first for
  function judges, screenshots for look judges. Screenshots after every UI-changing merge (owner rule).
- Flaky: #124, #159, #292, #296; ui-stress monkey seeds red on main (#259).

### 2.8 Preferences window - Paused

Doc `docs/PREFERENCES.md`. Done: P1 store/appliers/recovery (PR 181), keymap overrides (PR 196), interpolation /
node snap / wire style (PR 200). Next: P2 full-window page (Ctrl+Comma, built from Lens parts: search,
per-setting reset, factory reset, import/export, components list, read-only pod rules), P3 keymap editor, then
parity: every editor's keys rebindable, custom MatCaps/HDRIs, default node flags, component enable/disable.

### 2.9 Cloth engine (VBD + ZOZO) - Built, maintenance

Docs `docs/CLOTH.md`, `docs/GARMENT_PARITY.md`. Our own patched ZOZO build is the core backend (buckling patch;
release workflow `zozo-release`). VBD = fast interactive backend.
- Built: pattern garments, sewing, straps through buckles, prongs, snaps on touch, hardware from OBJ/USD/glTF,
  materials, tacks/gathers/darts/inflation/folds, layer order, describe-an-outfit, characters as colliders.
- Open: #221 ZOZO CUDA fold test (cloth owns), straps triggered by a character's hand, snaps on VBD, tearing
  through cloth/plasticity (parity "Add"), two-way cloth vs debris (ZOZO takes keyed colliders only).

### 2.10 Cloth pattern window (MD-parity UI) - Done (C1-C4)

Open, not started: collar/hood M:N edge pairing in auto-sew; sleeveless armhole pairing; trace holes; hardware
in software viewport; export all sizes; keymap Esc rows; live neural preview while dragging (needs 2.11 N3).

### 2.11 Orrun Drape (own neural cloth preview) - Paused

Doc `docs/NEURAL_CLOTH.md`. N1 merged (PR 85). Unmerged branch `claude/project-thread-ivxh3d` (batch option,
time limit, flushed logs, `local_only`). Resume: nightly data generation on the 4090 only (~400 samples a
night toward ~2000; tell the owner before dispatching on the PC), N2 PR with weights in `components.toml`
(bundle = true), N3 `drape_preview` command for the pattern window, N4 pins/layers/moving bodies.

### 2.12 Paint (own hand painter, poly + splat parity) - Paused after phase 1

Doc `docs/PAINTER_PARITY.md`. Phase 1 (one layer stack for UDIM texels + surfels) merged (PR 87). Next: phase 2
Paint window in Stage (layers/folders, live viewport, brushes, undo; key Y), 3 tools/filters/export presets,
4 high-to-low Warp bakers, 5 node fills/particle brushes. Retires the Blender Splat Painter add-on.

### 2.13 AI character painter - Waiting on the bake-off

Plan: https://claude.ai/artifact/HP2CXJ8q6EVPmmAk2ATWWQ. Owner decided: run the chosen model inside Orrun FX
(drop ComfyUI, IP-Adapter and the SDXL set from the installer). Phases: 1 bake-off of 4 routes on the 4090
(MV-Adapter, Z-Image + union ControlNet, MediaPipe, Marigold; licences checked), 2 painter core, 3 skin detail,
4 both workspaces. Writes ordinary Paint layers (`made_by: ai`). Later: slim skin-only fine-tune.

### 2.14 Characters (splatchar in `packages/splatchar`) - Built core, tracks idle

Docs `docs/characters/`. Built: MHR skeleton + anatomy SDF body, XPBD skin/fat (hero 93 ms/frame on 4090),
surfels on skin sheet, family traits, creation backend (identity sliders, presets, tiers, batch/reroll/promote),
M0/M2/M3 core in the app (char_* commands, Character object, mesh colliders), Poly P1 (PR 70 closed as stale
draft), Splat S1 film-look skin (PR 78 closed as stale draft).
- Open: Poly P2-P4 (mesh carried by skin sheet, Cycles); Splat S3/S4 (Cycles path-traces surface built from
  splats; scorecard rerun); workspaces W4-W6 (family tab, tools, polish, first-run pipeline choice); GPU field-row
  posing; `skin_mesh` switch to `splatchar.polymesh`; issue 94 follow-ups. Go/no-go: splats are NOT yet the
  final hero close-up look; default hero output = mesh.

### 2.15 Destruction - Done (D1-D5)

Doc `docs/DESTRUCTION.md`. Open: tearing through the metal plate, sheet-to-sheet contact, USD shell import,
contact filtering between bonded parts (bonds read 5-20% high), cone-twist/hinge limits, debris from impacts
without breaks, kinematic-to-dynamic switch, vehicle-break preset, energy gain of ~7% on unglued boxes.
Flaky: #345 (wood grain).

### 2.16 Smoke and fire (pyro) - Core done, look approved

Doc `docs/PYRO.md`. Built: sparse 8^3 tile gas solver, MGPCG, combustion, coupling, presets/nodes, own VDB
writer, Cycles look (owner: "the fire sim looks good"), smoke keeps its mass (Gas Domain v2, PR 334).
Open: host-side tile bookkeeping profiling (main speed lever), port Leapfrog Flow Maps (MIT), shaping operators
(disturbance/turbulence/shredding), emitter nodes, upres, Pyro Bake Volume, gas microsolver nodes, VDB
compression, thruster preset, gas domain per region (towns).

### 2.17 Sparse and sleeping solvers - Paused

Doc `docs/SPARSE_SOLVERS.md`. Done: rigid sleep, gas flat tile map, SPH BVH, muscle/metal/cloth/hair sleep,
activity regions + view policies (PRs 171-252). Next: one clean 4090 pod-crash-gate run to confirm the gas fix
in raw seconds; ZOZO frame skip; SPH hash grid sized by particles; gas domain per region.

### 2.18 Gates (phase 1 tank, phase 2 cryo pod crash) - Built as integration tests

Doc `docs/GATES.md`. Pod crash gate passes 19/19 with glass and pyro (PRs 89, 120, 144, 161); pod-heavy gates run
by hand only. **Hero/film crash scene parked by the owner** (single-frame test renders only). Missing for the
full gate: sparks, ragdoll pilot, two-way cloth/debris, modeled pod (boxes today).

### 2.19 Liquids, grains and scale (roadmap phase 4) - Not started

FLIP/APIC in Warp, Adaptive Phase-Field-FLIP, MPM for sand/snow/mud, MPM as shared medium, CPU/tiled paths beyond
24 GB. Parity "Add": viscosity, surface tension, whitewater, ocean spectrum, FLIP tank, particle fluid surfacing,
shallow water. Gate: pod skids through mud and shallow water. (SPH liquid exists today.)

### 2.20 Storm, lightning, presets, space (roadmap phase 5 + space track) - Not started

Storm wind fields, rain, clouds, lightning, spell preset library, differentiable art direction
(`optimize_params`), floating origin/double precision, nebula/planet atmosphere/star field/galaxy nodes.
Gate: full Orrun crash shot; space flyby gate.

### 2.21 Physical sound engine - Paused (owner: about 2 weeks from Dec 12)

Docs `docs/SOUND.md`. Built: rigid impacts, clicks/friction/floor, liquids (bubbles), metal shells + crumple,
Steam Audio reverb, Blender bridge. Resume branch `claude/project-thread-4ykood` (head 597af66, no PR).
Open: owner's pick on tinfoil pacing/tone (`compare_paced.wav` on the PC), RealImpact data run (partial data on
the PC at `C:\Datasets\RealImpact`, tell the owner before dispatching), listening pack v2 picks (steel crumple,
rolling ball near-silent, bubbles too loud), then phase 5 ear-tuning PR. Rule: demo clips leave clear silence
between sounds.

### 2.22 Film audio - Built

Set acoustics, event-conditioned foley (LoRA waits for licensed data), creature voice kit, sound assembly with
OTIO to DaVinci Resolve. Components with unpinned Hugging Face requirements are backlog B12 (deferred).

### 2.23 AI, agents, live link - Built

All AI live-link phases done (PRs 81, 103, 109): in-app MCP host with shared undo, Agent panel, image tools,
sim health, progress events, nightly vision-graded agent test. Open from the roadmap: verified clients per
release (Claude + a local Hermes agent), MCP/command API version + deprecation path (UPGRADE_PATH checklist),
help card per node shared with the agent skill.

### 2.24 Houdini-class core - Done (6 phases)

Attributes/groups/Spreadsheet, keyframes/expressions, flags, handles, assets, node/scene versioning (PRs
90-162). Parity "Add" items remain in `docs/FEATURE_PARITY.md` (for-each subnets, collision matrix, full force
set, guided sims, help cards, VOPs later, sim-needed mesh tools: remesh/tetrahedralize/VDB from mesh/scatter).

### 2.25 Blender retirement - Direction decided

Blender = compositing only. Order: 1 accidental deps (fluid surfacing, mesh repair, movies without VSE,
acoustics from USD); 2 sim-ready tags via F3 (no Blender tagging add-on); 3 Paint retires Splat Painter add-on;
4 look/ + lights + shot camera in Orrun (scenes have no camera/light objects yet); 5 mocap onto MHR + ARKit face;
6 field modeling replaces modeling/sculpting; 7 finals on Orrun Render after promotion. One thin "Orrun FX for
Blender" bridge add-on stays. Docs that still say otherwise: FEATURE_PARITY scope rule, SIM_READY_MODELING
(Blender add-on), RENDERING.md, ARCHITECTURE.md (Slang viewport / "C++ only", B54 marked target vs current).

### 2.26 Windows app, installer, components - Built, release steps missing

Doc `docs/WINDOWS_APP.md`, `docs/COMPONENTS.md`. Every PR builds a PyInstaller app + Inno Setup installer with
self-test and silent install/uninstall check; Components window with per-tool progress; pinned hashed downloads
(PR 336). **Not done:** versioning (pyproject is `0.0.0`), a real release workflow and Releases page (installer
is only a 30-day CI artifact), code signing, Nuitka, clear first-run no-GPU message, ComfyUI removal (owner
decision), components for film audio models where code landed.

### 2.27 CI and test infrastructure - Built, self-healing

Docs `docs/TESTING.md`, `docs/AGENT_WORKFLOW.md`. CI doctor (retry, watchdog, flaky quarantine, ci-broken),
per-job path filters, test impact selection (> 80% shared -> full), lockfile, SHA-pinned actions, Rust checks
and fuzzing, SBOM/attestations, ruff + ty ratchet. Merge queue needs an org-owned repo (owner: "maybe").
Rules: one owner per shared failure; no catch-up merges; push once per finished step; stack next phase on the
open PR's branch.

### 2.28 Review backlog (first deep review, Dec 13) - Mostly done

`docs/handoff/BACKLOG.md`. Phases 1, 2, 3, 5, 6, 7 merged; **phase 4 (crash safety, B15-B19) in PR 344**.
Deferred: B12 (HF requirements pinning; network-blocked, belongs to paused sound), B14 (runner tarball pin).
Declined by owner (don't raise again): B3 secrets Environment, outside-collaborator workflow approval, separate
runner account. Later: B43 big-file cleanups, B52 Rust candidates.

### 2.29 InsideOut (Blender add-on) - Frozen

Character generation moved into Orrun FX. Nothing to do.

---

## 3. Open decisions (owner's call)

1. When to promote Orrun Render (R8 hero gate + blind A/B).
2. Which AI painter route wins the bake-off.
3. Sound: tinfoil pacing/tone pick, then resume.
4. Merge queue (org-owned repo + Team plan) - "maybe".
5. What goes into the first pre-release candidate (see PRE_RELEASE.md section 1).
