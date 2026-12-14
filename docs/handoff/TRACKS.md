# Tracks: state, open PRs, next steps (as of Dec 13, 2026, 9:40 AM Pacific)

Times below are Pacific. "Open PR" means ready with auto-merge on at handoff time; check `gh api
repos/ToraEch/orrun-fx/pulls?state=open` for the live list. Several of the owner's threads were still finishing
work when this was written: they open their PRs themselves, so look for new PRs with the titles below before
starting the same work (one writer per area).

## In flight at handoff

| Track | Work | PR / state | Next step after it lands |
|---|---|---|---|
| Compiled core | Out-of-core splat LOD writer (`stream.build_splats`), Rust `lod_select` chunk tree, Rust mesh clustering and edge dedupe | **PR 290** open | Dropped: splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path; no more splat LOD work |
| Compiled core | `splat_levels` in Rust (eigh/reduceat per level; numpy does ~450k splats/s on 4 CPUs) | Dropped (splats are import/export only, Dec 14) | Mesh bucket prep to Rust, per-face/point attrs on streamed meshes, GL buffer reuse |
| Renderer | S2: trace streamed chunks directly (per-chunk BVH under a top-level BVH, compact 20-B records) | In flight ("Renderer: Trace streamed chunks directly") | Hybrid sphere red -12% (N9 open item), 4090 bench numbers for N9 |
| Field modeling | FS5 inner structure (wood rings, layers, ribs, rebar, cores) | **PR 289** open | FS6 growth |
| Field modeling | FS6: rust, ice and frost growing on fields | In flight ("Poly: Grow rust, ice and frost on fields") | FS leftovers (see below), then F5-F8 |
| Hair | H8 film-density fur from guides | **PR 287** open | H8b in flight |
| Hair | H8b: Groom tool in Stage (shelf Groom tab, smooth brush, Shift+LMB smooth) | In flight ("Splat+Poly: Add the Groom tool to Stage"), stacked on PR 287's branch | Hair track then done (H1-H8) |
| Stage UI | File > Export menu, solver Lens, Ctrl+K runs, big-mesh repaint on the GPU | **PR 286** open | Export Smoke and Fire **sequence** (needs a cache-safe design); post-merge screenshots |
| Cloth | C4: auto sewing, image to pattern (trace), pattern picture | **PR 285** open | Smaller items: hardware in software viewport, export all sizes, keymap Esc rows, sleeveless armhole pairing, collars/hoods in auto-sew |
| Rig | A8 part 1: BVH import, own walking rig, retarget to any skeleton | **PR 282** open | A8 part 2 (app side: BVH import as keys, mapping in Pose Lens); speed gate missed (1000 quad frames 5.6 s, limit checks dominate -> GPU limits) |
| Unified field | Design doc "Beyond fields and splats" (one material field per object, phases U0-U6), `docs/UNIFIED_FIELD.md` | U0 baseline built (owner's go Dec 14); colour test and colour quality measured (PRs 335, 347) | **U1 approved Dec 14** (brick store, own thread) and renderer support (own thread) |

Merged today and done: N9 young cache (PR 284), S1 splat streaming (283), streamed meshes (281), Glossy and
Transmission passes (288), FS4 colliders (277), drag speed (278, 280).

## Per track: where to read, what's next

### Compiled core (Rust) - `docs/NATIVE_CORE.md`, `docs/PERFORMANCE.md`
- Rust crate builds a wheel; `native.has(name)` gives an old-wheel fallback. Streamed folders: `orrunfx.stream/1`
  (points/splats) and `orrunfx.meshstream/1`; spec in NATIVE_CORE.md "Streamed results". LOD cache under the
  node cache (`ORRUNFX_LOD_CACHE*`). Disk node cache and crash-safe checkpoints already exist (PRs 190, 265).
- Measured: 10B-scale tables select 6 ms (points) / 14 ms (mesh) in Rust; splats 10M build 22 s, ~900 B/splat
  per bucket peak.
- Next: mesh bucket prep in Rust (no more splat level or splat streaming work: splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path); streamed mesh attributes; GL buffer reuse; frustum
  aspect in compare mode.

### Orrun Render - `experimental/orrun-render/`, notes `notes/renderer-*.md`
- **Isolation rule:** stays separate (own package `orrunrender`, own `renderer-*` workflows, nothing imports it,
  not wired into the app) until the owner promotes it. Thread prefix "Renderer:".
- Real-time path tracing for the viewport: 1080p, 1 spp + skin-glued light cache + GPU denoiser. All cached
  scenes > 30 fps on the 4090; the moving-camera quality gate (FLIP <= 0.10) is close, see notes/renderer-n8/n9.
- Offline: spectral, random-walk SSS through splats, biophysical skin, hair BSDF, Principled v2, multilayer EXR
  with Blender pass names, Cryptomatte, light groups, Glossy/Transmission passes.
- Benches: `renderer-bench` label on a PR runs on the 4090 (or a pod). Phase PRs auto-merge (squash) on green.
- **Reads the unified field (U4, owner's go Dec 14):** both modes (real-time viewport, film-quality finals) trace
  field bricks directly; splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path. Phases FR0 harness (CPU reference, PR 348) ->
  FR1 GPU field hits (done; sharp edges: U1 now stores edge cells, FR3 reads them) -> FR2 BC7 tile materials (done) -> FR3 U1 reader + edge data -> FR4 brick-glued caches + motion
  vectors -> FR5 viewport from bricks -> FR6 film mode (per-surface skin channels, recipe detail displaced at hit time, SSS by distance sign, volumes, EXR) -> FR8 strand
  hair primitive (vellus hair) -> FR9 posed bodies via shell maps -> FR7 = R8 hero gate + finger macro gate (photoreal close-up). FR4 also moves the N3b skin
  exit-light cache onto brick facings.
  Plan doc https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7, note `notes/renderer-field.md`.
- Next: S2 (in flight), hybrid sphere colour, N9 4090 numbers. **After Thursday only:** Open4DGS importer
  (check MIT vs AGPL parts first) and a study of its compact per-splat motion format; adopt OpenUSD
  `UsdVol.ParticleField` for splat import/export there. Don't integrate NVIDIA ovrtx (closed licence).
- Don't retry (measured failures): cache as a per-path control variate, clamping cache-update rays, mean-of-ratios
  view weighting. Details in the notes.

### Field modeling - `docs/FIELD_MODELING.md`
- F1-F4/F4b built (fields in the graph, profiles/greebles, real materials, live GPU view and BoxCutter-style
  tools in Stage). FS1-FS4 built (damage, melting/erosion/pour/acid, welds/morph/ice/harden, field colliders),
  FS5 in PR 289, FS6 in flight. Field tools appear as a shelf "Fields" tab in Model while a field node is selected.
- Left after FS6: welds from sim contacts, rigid bodies vs fields (Newton SDF shape), ZOZO vs fields, moulds that
  warm up, bars that bend/yield, stirrups, stripes on field meshes in viewport. Then F5 splat output, F6 clean
  quads (measured gate), F7 GPU meshing/adaptive cells, F8 sculpting.
- Gotcha: splatchar lives in `packages/splatchar` (`pip install -e packages/splatchar`), not the archived repo.

### Anatomical rig and animation - `docs/characters/anatomical-rig.md`, `docs/ANIMATION.md`, notes `notes/rig-*.md`
- Muscles as rods, real ligaments and joint limits, body build limits motion, activation from motion, IK control
  rig in Stage, Dope Sheet/onion skins/pose library/live flesh, scene format 4 (per-joint channels). 4090 drag
  end to end 8.7 ms (gate 16 ms passed).
- Speed warnings are **parked** (owner: rabbit hole); range of motion is the core.
- Next: A8 part 2 (app side), GPU limit checks for batch retarget, then A9 layered body query (hair thread waits
  on `BodyQuery.query` / `body_query_point` and channel `piloerection:<region>`), A10 wounds. Open: knee >95 deg
  hamstring/calf flip, heavy-body gate via skin contact.

### Hair - `docs/HAIR.md`
- H1-H7 built (groom fields, strands sim on the shared sim clock, air drag, gas wind, wet/singe), H8 in PR 287,
  H8b in flight. Done after that.

### Stage UI - `docs/UI_DESIGN.md`, `docs/WORKSPACES.md`, notes `notes/stage-ui*.md`
- Stage is the only UI. The design system is a private Claude doc of the owner's (ask to share); the repo side is
  `theme.py` TOKENS, `app/stage/`, `app/names.py`, `app/stage_model.py`, `test_ui_lint`,
  `test_stage_consistency`.
- Next: Export gas sequence; Classic dead-code cleanup; any bugs from the next deep judge round (only after a big
  UI change).
- Local GL tests: see SETUP.md.

### Cloth - `docs/CLOTH.md`, `docs/GARMENT_PARITY.md`
- VBD (fast) + ZOZO (our own patched build, core backend). Pattern window C1-C3 merged, C4 in PR 285. The cloth
  engine (solvers) and the pattern UI are separate areas; don't change solvers from UI work.
- Paused: live neural drape preview (Orrun Drape, `docs/NEURAL_CLOTH.md`).

### Sparse solvers - `docs/SPARSE_SOLVERS.md`, note `notes/sparse-solvers.md`
- Paused at handoff. Next steps when resumed: one clean 4090 pod-crash-gate run on a normal pod (by hand) to
  confirm the gas fix in raw seconds; ZOZO frame skip; SPH hash grid sized by particles; gas domain per region.

### Destruction, pyro, liquids - `docs/DESTRUCTION.md`, `docs/PYRO.md`, `docs/GATES.md`
- No thread at handoff. Pod-heavy gates (`pyro-look`, `pod-crash-gate`) are by hand only.

### Unified material field - `docs/UNIFIED_FIELD.md` ([design doc](https://claude.ai/artifact/BeJ5ZJMD4xpeUZvkmnwiLU))
- One adaptive field per object (shape, matter, spectral light, motion) in a sparse tree of 8x8x8-cell bricks,
  read and written by the modeler, every solver and the renderer. Splats, quads, particles and strands are
  throwaway views made from bricks. U0 done (Tora's go, Dec 14); U1 approved by Tora Dec 14 after the colour
  quality study, with renderer work to support it. U2 approved Dec 14 (built); U3 and later need their own go.
- U0 measured (`python -m orrunfx.unified.baseline`): a surface brick (8x8x8 cells) holds 32 quads on hard
  surfaces, 54 on smooth ones, at any resolution. Target it set: a static surface brick with every channel at most
  1.5 KB in memory (3 B per voxel; the compact splat store costs 1.66 KB a brick on the hard object), at most
  3.5 KB on disk with LOD, views from bricks under 6 us a splat on 4 CPUs. A dense float16 distance alone is 1 KB a
  brick, so other channels must be coarser than per voxel.
- Colour test (Tora asked, Dec 14): colour is a flat layer of 4x4 tiles per brick and facing, not a voxel channel
  (per voxel needs 6-7x the memory for less accuracy). At a texture's memory it looks like that texture at half
  resolution. Colour quality (PR 347): a least-squares bake, BC7 4x4 tiles and a tile set per object reach a
  same-size texture re-bake at 46-60% of the texture's memory (about 40-100 B a brick), so textured props can move
  to the field. U1 colour = 4x4 tiles per brick, facing and object, BC7; 0.75 texel for full quality, adaptive
  tile size where memory matters. PBR maps measured in U1: roughness + metal in BC5 (not one BC7 ORM tile, which
  loses 1 to 3 dB), normals in BC5 (0.7-0.9 degrees), occlusion BC4 only when wanted (the path tracer computes it).
- Hold list (Dec 14; still in force now that U1 is the direction: held work moves into U2 views and U4 renderer): don't start splat/mesh LOD work in Rust (splat_levels,
  mesh bucket prep, streamed mesh attributes, GL buffer reuse), field modeling F5/F7/F8 (F6 can start on U2's quads), new
  field-solver bridges (welds from sim contacts, rigid bodies or ZOZO vs fields, moulds) or splat-only renderer
  features after S2. Safe to keep building: Stage UI, CI/security backlog, cloth, hair, rig/animation, gas and
  sparse solvers, the renderer's core, USD/VDB export.
- Phases, one PR each: U0 measure baseline (bytes per element, conversion times), U1 brick store on
  orrunfx.stream/1, U2 views from bricks, U3 solvers write back (replace FS2/pyro/destruction bridges),
  U4 renderer reads the field, U5 neural detail codes, U6 field language (emit Warp first, MLIR later).
- Decided by Tora: U0 sets the bytes-per-element target (no fixed 64 B); the "physics as compression" test waits for U0.
- U1 must support: instance references (forests: one tree, many instances), user-defined custom channels
  (for example mana density and flow for invented flora), and edits stored as non-destructive layers.
  **U1 built** (`orrunfx.unified.bricks`, UNIFIED_FIELD.md "U1"): u8 narrow-band distance (512 B a brick),
  levels with a dense top, surface tiles in real BC7/BC5/BC4 blocks, custom channels at 1/2/8 cells a sample,
  layers (union, subtract, intersect, replace, offset for sculpting, paint) with `resolve`, instances at 52 B,
  `orrunfx.stream/1` folders (kind "bricks") Orrun Render reads with numpy. U0's objects at 512 cells: about
  700 B a brick in memory and 900 B on disk with colour, roughness/metal and normals (1.2 KB / 1.6 KB with
  materials twice as fine as the shape); targets 1.5 KB / 3.5 KB. Textured props import as one store per mesh.
  **U2 built** (owner's go Dec 14; `orrunfx.unified.views`, UNIFIED_FIELD.md "U2"): splats (export only), quads, particles and strands made from a store on demand (dual contouring on the bricks' corners, sharp edges from the stored planes), 2.4-2.7 us a splat with colour on 4 CPUs (target 6; U0's chain 6.1), quads 2.4 us, posing a deform view (linear blend skin, 0.3 us a splat; was 6.4), instances and levels, regions remade bit-identically; the Field Views node hands them on as geometry.
- U4 also draws the viewport straight from bricks (solid, x-ray, lit) at 30 fps on a 4090; splats are import and export only (owner's decision, Dec 14): no splat viewport, fallback or storage path. Seam rules and "no pop when entering the shot" rules are in the doc.
- Nature: plants grow from botany rules (port Infinigen's BSD-3 rules, no Blender dependency) on top of FS6 Field
  Grow; spectral leaf light from PROSPECT-D/PRO; Poly Haven CC0 scans as inputs and gate reference; erosion and an
  ecosystem node. Invented flora: growth can follow any channel, invented pigments, mana drives emission.
- AI stays optional: every control is a plain tool; neural detail codes are compression only, with a no-neural setting.

### Paused or frozen
- Sound (paused until about Dec 26), Preferences window, neural cloth, painter, InsideOut (frozen).

## Open decisions (the owner's call; don't decide them for Tora)
- Merge queue on main: needs an org-owned repo (and a $4/mo Team plan for 60 jobs). Left as "maybe".
- Leaner-workflow evaluation: tokens per PR compared with the Dec 12 baseline (in progress on the owner's side).
- When to promote Orrun Render into the app (hero gate R8 / blind A/B by the owner).
