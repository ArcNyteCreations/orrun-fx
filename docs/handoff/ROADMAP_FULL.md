# Orrun FX: full roadmap, every track (as of Wednesday Dec 23, 2026, 8:00 PM Pacific)

The plan for every track: the direction the owner locked in on Dec 14, the priority order, each track's state and
what comes next, and what is held or dropped. What has to happen before the first pre-release candidate is in
the companion file [PRE_RELEASE.md](PRE_RELEASE.md); the short per-track working view for threads is
[TRACKS.md](TRACKS.md).

No dates or effort estimates appear here on purpose (owner's rule): options are judged on merit, not effort.
Times are Pacific. "Owner" = Tora (GitHub `ToraEch`).

Live state always wins over this file:
`gh api "repos/ArcNyteCreations/orrun-fx/pulls?state=open"` and `gh api "repos/ArcNyteCreations/orrun-fx/issues?state=open"`.

---

## 0. Direction

### 0.1 Locked in by the owner (Dec 14): "No more temp tech, we're locked in."

- **One unified material field** is the data model for objects: a sparse tree of 8x8x8-cell bricks per object
  (u8 narrow-band distance, sharp-edge data, BC7/BC5/BC4 surface tiles for colour and PBR, custom channels,
  non-destructive layers, instances). Modeller, solvers and renderer read and write it. Quads, particles,
  strands and splats are views made from bricks on demand (`docs/UNIFIED_FIELD.md`).
- **Bricks are rendered directly by Orrun Render**, which must be both **real-time** (viewport 1080p 30 fps on
  the 4090) and **film quality** (replaces Cycles for finals). No other viewport path is planned for the field.
- **Splats are import and export only.** No splat viewport, no weak-GPU splat fallback, no splat storage, LOD
  or look work. Splat-only renderer features are dropped.
- **Hair is real strands** (renderer FR8 strand primitive). No splat hair.
- **Characters become photoreal humans on bricks** (biophysical skin from traits, shell posing, strand hair).
  Bar: a finger at extreme close-up with vellus hair visible.
- **Quads go out for Blender export** (U2 views). Blender stays for compositing only.
- **No temporary tech:** don't build a stopgap that the locked-in direction would replace.

### 0.2 Priority order

The owner's order (Dec 19), which replaces the Dec 14 one:

1. A complete human body.
2. The app UI works and is clean.
3. Soft and hard surface modelling, crisp and working.
4. The Map: a map of the objects in the scene around you (shipped, PR 562).
5. Simulations complete, seamless, to Houdini's standard.
6. Everything else.

Standing since Dec 23: nothing may be worse than Blender, and users get the settings Blender gives. Each feature
plan lists Blender's settings for its area and leaves no silent gaps. The app is to make the owner's Orrun stories
visual, for someone who is not a trained 3D artist. Compositing stays in Blender. Free tools, assets and data only.

**0.1.0-rc.1** has not been tagged ([PRE_RELEASE.md](PRE_RELEASE.md)); an unsigned Windows test pre-release has
been published.

### 0.3 Standing direction (unchanged)

- **Bar:** better than Houdini for simulation, better than Marvelous Designer for garments, the very best
  renderer and a next-gen modeller (beyond parity, not parity). Quality wins over speed; pick the more accurate
  option by default.
- **Bold is the north star:** don't follow already-trodden paths unless it's the only way.
- **Future-proof for huge scenes:** the "living town" benchmark (a whole town, live sims, a rigged character
  interacting) at about 10 billion elements. Out-of-core everywhere, crash isolation, autosave and checkpoints
  so no one loses hours of work. Known limits today: Warp 2.1B-element arrays, sim cache RAM-only for some
  solvers.
- **AI helps, never forced:** every control is a plain tool; the agent is optional.
- **Stage is the only UI**, in the Gamma look. **Only free tools**; every outside tool or model goes in
  `components.toml` + `docs/COMPONENTS.md`. Tools inside Orrun FX get window names, not product names.
- **Orrun Render is promoted into the app for rc.1** after the FR7 gates; until then Cycles via Blender is only a
  reference for FLIP tests. Nothing new is built on the Cycles path.

---

## 1. In progress and queued (Dec 23, 8 PM)

| What | State |
|---|---|
| New layout (two glass "L" bars, Blender-style sidebar) and the missing basics (name, list, select, transform, duplicate, one material, search, Render button) | Being built |
| Rocks, cliffs and textured terrain (PR 676) | Open |
| Plants for Earth, alien and magical worlds; scattering (PR 679) | Open |
| Taps, hoses, drains and pumps (PR 688) | Open |
| Renderer tests: memory and shader cache (PR 689) | Open |
| Skin traits: tone, freckles, moles, peoples, an orc skin | Being built |
| Rename to Orrastra (file type `.orrun` and internal names stay) | Queued, after the open PRs |
| Village and ruins builder | Queued, after the layout, plants and destruction |
| Cliff rock: craggier texture and finer displacement | Later |

---

## 2. Tracks

### Shipped since Dec 14

- **Renderer:** Slang/Vulkan viewport and film mode replaced the Warp renderer (FR3-FR6, FR8, FR9); Rendered view and
  final renders in the app; film v2-v4 (about Cycles speed; speed work then stopped by the owner); motion blur and
  OCIO; HDRI and depth of field.
- **Field and scenes:** unified field U1 and U2; Rust brick core; scene composition (layers, references, payloads).
- **Nodes:** fast node editor, zones and Bake (N4), forces and microsolvers (N5), materials, values and the missing
  Blender nodes.
- **Modelling and rigging:** mechanical rigs, bones and weights, poly cage, sculpt, a second modelling round (curves,
  NURBS, welding, UV and retopo), one rig skeleton and animation core, drag posing, live in-betweens, one Dope Sheet.
- **Characters:** brick stores, skin detail, grown hands and skeleton, scanned-skin import, import a body and pose it,
  Match Points, simulated muscle, fat and skin.
- **Sims:** Slang sim kit; MPM sand, snow, mud and jelly; FLIP and open water; unified cloth solver; shared cache and
  no domain boxes; sims acting on each other; weather; fire; destruction; force objects; black hole, portals, glow,
  lightning and a star sky; heat map.
- **Look and world:** lighting presets and Blender lights, film cameras and render settings, IMAX, 3D and anime look,
  terrain generator, game windows in the scene.
- **App:** Stage with benches, scene map, painter, Library, USD/Alembic/glTF/FBX import and export with command-line
  rendering, bakes that survive a close, AI code mode.


Status words: **Done**, **Active**, **Built** (in use, maintenance only), **Paused** (stopped by the owner,
resumable), **Frozen**, **Queued** (approved, not started), **Held** (waits on the unified field so nothing is
built twice), **Dropped** (replaced by the locked-in direction).

### 2.1 Orrun Render on the unified field - Active, priority 1

Code `experimental/orrun-render/` (package `orrunrender`), notes `docs/handoff/notes/renderer-*.md`
(`renderer-field.md` for the field work). Field plan (Claude doc): https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7.
The renderer thread owns `RENDERING.md`, the orrun-render README and the renderer notes; this section follows them.

**Isolation rule (owner):** stays separate until promoted; promotion into the app is now an rc.1 blocker (after the
FR7 gates). Own package, own `renderer-*` workflows, nothing in
the app imports it, thread titles start "Renderer:". Phase PRs auto-merge on green. Benches: label
`renderer-bench` runs on the 4090 or a RunPod pod; never compare times across machines.

**One renderer, two modes, reading bricks directly:** real-time viewport (1080p 30 fps on the 4090) and film
quality finals (replaces Cycles). Required output: multilayer OpenEXR, scene-linear (ACEScg or Linear Rec.709,
tagged), Blender/Nuke pass names, Cryptomatte, light groups; no deep EXR.

| Phase | What | State |
|---|---|---|
| FR0 | CPU reference: brick stand-in on the U1 contract, exact trilinear ray intersection, U0 test data | Done (PR 348) |
| FR1 | Field as a primitive in the Warp path tracer (brick BVH, cell walk, normals, AOVs) | Done (PR 351). Sharp edges need edge data: U1 stores it, FR3 reads it |
| FR2 | Colour and PBR from BC7/BC5 tiles by brick and facing | Done (PR 355). Judge round: all "on track with changes", owner took every ask |
| FR3 | Read U1 stores (golden file `tests/data/unified/golden-bricks/`), sharp-edge cells, facing-frame normal tiles, exact mesh distance on import; judge asks: cubic magnification, 16x16 hero tiles, Cycles reference with FLIP per region, edge-speck check | Done (PR 398) |
| FR4 | Light caches glued to brick facings (incl. the N3b skin exit-light cache), denoiser, viewport firefly clamp, filmic display transform (EXR stays linear), motion vectors | Done (PR 407) |
| FR5 | Viewport straight from bricks (LOD by footprint, dithered); 1080p 30 fps on the 4090; no splat fallback | Done (PR 443) |
| FR6 | Film mode: biophysical skin as per-surface channels (bake + read), fine relief from detail-recipe channels as hit-time displacement, SSS by distance sign, volumes by delta tracking, EXR passes | Done (PRs 411, 432) |
| FR8 | Strand hair primitive (Huang near-field BSDF with melanin, vellus) | Done (PRs 406, 454) |
| FR9 | Posed and simulated bodies: rest-space store traced through a posed prism-tet shell (shell maps), blended deformation-gradient normals, rest-space SSS and caches, shell motion vectors | Done (PRs 418, 454) |
| FR7 | = R8 hero gate + finger macro gate (photoreal finger close-up with vellus hair vs photo and Mitsuba 3), owner's blind A/B decides promotion | Not an rc.1 blocker (owner, Dec 18); weekly regression check |

**Built before the field (still the base the FR phases reuse):** bench harness and hybrid core (R0-R1, PR 69);
spectral with 4 hero wavelengths and Mitsuba 3 as reference (R2, PR 84); random-walk SSS (R3, PR 93); biophysical
spectral skin (N1, PR 135), hair BSDF (PR 191), Principled v2 (PR 228), Glossy/Transmission passes (PR 288);
Owen-scrambled Sobol and light tree (PRs 177, 179); skin-glued light caches for 1080p30 (N3, PRs 215-254); own
viewport denoiser (N6, PR 258); cache bias floor, moving-camera fixes, young cache paths (N7-N9, PRs 268-284);
EXR passes, Cryptomatte, light groups (PRs 139, 288).

**Targets** (design doc): furnace <= 0.5%; FLIP <= 0.03 vs reference; 2/3 of Cycles' relMSE at 60 s; spectral
dE <= 1; hero scene fits 24 GB with 8 GB spare; the owner's blind A/B wins 2 of 3.

**Open beyond the FR phases:** N4 inverse skin from photos (character plan: photo-to-skin after the
pre-release), N5 unbiased neural control variate, R6 path guiding / ReSTIR, R7 optional OptiX (only if ray cost
misses targets). Skin mesh G/B +1.2/+2.6% vs Cycles is unexplained since R3.

**Dropped (splats are import/export only):** S2b compact splat records and splat side tables, `rays 1` default
and N10 leftovers for the splat path, splat hair, splat viewport fallback. S1/S2 splat streaming stays as built
but isn't developed further.

**Queued, needs the owner's go:** Open4DGS importer (multi-camera video to 4D splats, import only, converted to
the field; check MIT vs AGPL parts first) and OpenUSD `UsdVol.ParticleField` for splat import/export. Don't
integrate NVIDIA ovrtx (closed licence).

Don't retry (measured failures): cache as per-path control variate; blend weights from image bias; clamping
cache-update rays; exact Lambert unshadowed light at N3c; removing N3c MIS weight; jittered cache lookup; mean
of ratios view weighting.

### 2.2 Unified material field - Active (the foundation)

Doc `docs/UNIFIED_FIELD.md` (design doc https://claude.ai/artifact/BeJ5ZJMD4xpeUZvkmnwiLU, owner only). The U1/U2
threads own the unified-field status lines; this section follows them.

| Phase | What | State |
|---|---|---|
| U0 | Baseline: bytes per element and conversion times; sets the budget | Done (PR 330; colour test PR 335, colour quality PR 347) |
| U1 | Brick store on `orrunfx.stream/1` (kind "bricks"): u8 distance, levels, edge cells, BC tiles, custom channels, layers incl. sculpt offsets, instances | Done (PR 354) |
| U2 | Views from bricks: quads (Blender export, F6), particles, strands, splats (export only), deform views for posing, Field Views node | Done (PR 397) |
| U3 | Solvers write back (replaces the FS2/pyro/destruction bridges) | Needs the owner's go |
| U4 | Renderer reads the field | = the FR phases in 2.1 |
| U5 | Neural detail codes (compression only, with a no-neural setting); only if the detail recipe and exemplars fall short | Needs the owner's go |
| U6 | Field language (own DSL, Warp first, MLIR later) | Needs the owner's go |

- Budget from U0: a static surface brick with every channel <= 1.5 KB in memory, <= 3.5 KB on disk with LOD,
  views under 6 us a splat on 4 CPUs. U1 measured about 700 B a brick in memory and 900 B on disk with colour,
  roughness/metal and normals; U2 views 2.4-2.7 us a splat, quads 2.4 us, posing 0.3 us.
- Colour = a flat layer of 4x4 tiles per brick and facing (not per voxel); least-squares bake + BC7 reaches a
  same-size texture at 46-60% of its memory. Roughness + metal BC5, normals BC5, occlusion BC4 only when wanted.
- Must support instance references (forests), user-defined custom channels (e.g. mana), edits as
  non-destructive layers. Nature plan: botany-rule growth (Infinigen rules, BSD-3), PROSPECT-D leaf optics,
  Poly Haven CC0 scans as gate reference.

### 2.3 Node networks - Active, priority 2

Plan (Claude doc): https://claude.ai/artifact/XYKBHWqpATYNxBzzSpPJNh. Design approved before code; nested
networks live in one graph (no separate SOP/DOP contexts).

| Phase | What | State |
|---|---|---|
| N1 | Node look: far/mid/near zoom, a sentence per node, counts and cook ms, info card, socket shapes, wire weight | Done (PR 349) |
| N2 | Editing speed: copy/paste, insert on wire, wire to empty = add menu, reroutes, boxes, notes, broken edits kept | Done (PR 353) |
| N3 | Network layer: Subnet node, Enter/U, path bar, assets in place, help cards, Graph full view | Done (PR 352, scene format 8) |
| N4 | For-each / repeat / simulation zones + Bake | Done (PR 371) |
| N5 | Forces, gas microsolver nodes, particle operators | Done (PR 410) |
| N6 | Bundles and closures, visual kernels | |

Field-node previews and counts, zones over fields and field-to-solver nodes build on U1/U2 (no separate bridges).
The Houdini-class core under it is done (attributes/groups/Spreadsheet, keyframes/expressions, flags, handles,
assets, node and scene versioning; PRs 90-162); parity "Add" items stay in `docs/FEATURE_PARITY.md`.

### 2.4 Hands-on modelling and rigging - Active, priority 3

Plan (Claude doc): https://claude.ai/artifact/Fotk7inQpeS5NvnXEUg3EH. Modes Object / Edit / Sculpt / Rig (Pose and
Weights inside Rig). Hand edits are one Field Edit node of operations on named features, re-applied when
upstream changes. Element selection colour is its own orange token.

Order: M0 bevel tools (Done, PR 350) -> M1 Edit mode (Done, PR 364) -> **R1 mechanical rigs** (hinges, pistons,
gears; Done, PR 367) -> M2 poly
cage (Done, PR 434) -> R2a bones and weights (Done, PR 376) -> M3 character sculpt on brick stores (Done, PR 455) ->
R2b (Done, PR 425) -> R3 creature plan editor -> M4 power tools.

### 2.5 Characters: photoreal humans on bricks - Active, top priority

**Since Dec 20:** growing a body from layers was dropped as the base. A character now starts from an imported,
near-photoreal mesh with our rig, and bones, fat and muscle add only subtle detail. The finger gate work stopped
(owner, Dec 19). The table below is the Dec 14 plan.

Plan (Claude doc): https://claude.ai/artifact/2HPx6Gji7bPRBf5MeNPWx4 (judge round taken; "Decisions after the judge
round" section wins). Current code: `src/orrunfx/character/core` (MHR skeleton, anatomy SDF body, XPBD skin/fat, family
traits, creation backend) and the anatomical rig (`docs/characters/`).

- A character = brick stores (body plus separate hero stores for hands and face at about 0.25 mm, as instances).
- Skin = six biophysical values per surface point (melanin stored, Lab derived; blood from traits and anatomy),
  as surface tiles (two BC6H tiles, gate dE < 0.5 vs f16), never painted RGB. Users can paint over each layer.
- Fine detail from a recipe at render time (ridges, pores, Langer's-line relief), not finer bricks.
- Posing: the store stays at rest, a shell moves (renderer FR9). Hair: real strands (FR8).

| Phase | What | State |
|---|---|---|
| C0 | PR 307 (A8 part 3) updated and merged | Done (PR 307) |
| C1 | Stores + skin channels from traits (waits U1/U2 merge); bytes measured | |
| C2 | Detail recipe + format note + CPU reference + baked 0.05 mm finger | |
| C3 | Posing via shell (FR9): fist clench, pores fixed in rest space, knuckle wrinkles | |
| C4 | Strand hair (FR8): vellus on the back of the finger | |
| C5 | Live blood: grip whitens a fingertip, flush reddens cheeks | |
| C6 | Finger gate (= FR7): FLIP per region + the owner's blind A/B (owner shoots a polarised macro reference) | |

**Dropped:** splatchar Splat S3/S4 (Cycles tracing splat surfaces), splats as a character look, Poly P2-P4 as a
separate mesh path (characters ship mesh output in 0.1.0-rc.1, then move to bricks). Workspaces W4-W6 are re-planned
inside the C phases. All of C1-C6 are rc.1 blockers (owner, Dec 14).

### 2.6 Stage UI and the Gamma look - Active

Docs `docs/UI_DESIGN.md`, `docs/WORKSPACES.md`, notes `docs/handoff/notes/stage-ui*.md`. Gamma design bible
(owner approved): https://claude.ai/artifact/An3hbwe3XqMFW4WWgeLUeS. Dark by default; Light = lighter stage and
pale blue glass.

- Done: Stage S0-S6, Stage-only (PR 223), File > Export (PR 286), judge fixes (PR 319); Gamma phase 1 materials
  (PR 333), phase 2 layout (PR 340), phase 3 selection and edit boxes (PR 356), phase 4 timeline drawer and panels
  (PR 358).
- Phases 5 Dark/Light, 6 design docs, 7 view modes (PR 359, merged). The Rendered view mode hooks to Orrun Render
  at its promotion (rc.1).
- Next: one deep judge round on the candidate build (after the whole Gamma chain); Classic dead code (B43);
  "Simulate only what's in view (preview)" toggle off by default; Bake wiring for sim-process crash toasts (B15);
  big-mesh repaint cost; Sola's ideas (timeline heat-strip, pre-flight cost check, linked Lens/graph highlights).
- Owner's open idea: Vael's "no manual save, history ribbon" as app-wide work (asked, no answer yet).
- Rules: screenshots after every UI-changing merge (1366 and 1920, at 2x for the owner); judges only after a big
  UI change.

### 2.7 Field modelling (hard surface SDF in the graph) - F1-F4b + FS1-FS6 done

Doc `docs/FIELD_MODELING.md`. Done: F1-F4b (fields in graph, profiles/greebles, materials per part, live GPU view
and BoxCutter-style tools) and FS1-FS6 (damage, melt/erosion/pour/acid, welds/morph/ice, field colliders, inner
structure, growth).
- **F6** clean quads: built (Field Quad Remesh; gate passes on all four parts, docs/FIELD_MODELING.md "F6"). Next **F6b** regular quads (judge round 2026-12-14).
- **Held:** F7 GPU meshing / adaptive cells (U2 views make it), new field-to-solver bridges (sim-contact welds,
  rigid or ZOZO vs fields, moulds: become U3 write-back).
- **Dropped:** F5 splat output (U2 makes splats for export). **Replaced:** F8 sculpting -> M3.
- Leftovers that stay valid: growth reading the scene, icicles, salt crust. Flaky: #205, #331.

### 2.8 Compiled core (Rust) - Built, hardening only

Docs `docs/NATIVE_CORE.md`, `docs/PERFORMANCE.md`. Rust is a small CPU core for measured hot loops and binary
readers/writers, one kernel at a time under a 1.5x gate (no Rust UI, graph, commands, scene format, MCP or
solvers). Done: core phases 0-5, disk node cache + crash-safe checkpoints (PRs 190, 265), bake process (216),
streamed points/meshes/splats (279-302), boundary hardening (322), fuzz targets (316, 343).
- **Held / dropped:** splat LOD and splat levels (dropped), `PointLOD.build`, mesh bucket prep, streamed mesh
  attributes, GL buffer reuse (held: the viewport moves to bricks in FR5).
- Open and safe: B52 candidates (VDB read/write, OBJ import) once golden-byte tests exist; B50 abi3 wheels for
  Linux/macOS (until then nothing may require the core).

### 2.9 Anatomical rig and animation - Active

Docs `docs/characters/anatomical-rig.md`, `docs/ANIMATION.md`, notes `docs/handoff/notes/rig-*.md`. Done: A1-A7,
A8 parts 1-2 (BVH import, retarget, mocap as keys, root track format 5). 4090 drag 8.7 ms (gate 16).
- Done: A8 part 3 (PR 307: UsdSkel import, follow-through, 60 s clip 27 s -> 3.6 s).
- Next: mapping saved with the character; slide after resampling; root row in Dope Sheet; GPU limit checks; then
  A9 "one body for every solver" (`BodyQuery`), A10 wounds. Open: knee > 95 degrees hamstring/calf flip;
  heavy-body skin contact gate. Speed warnings parked (owner). Flaky: #269, #308.

### 2.10 Hair, fur, appendages - Done (H1-H8b)

Doc `docs/HAIR.md` (PRs up to 304). Leftovers: Smooth strokes not cached; 2M-fibre GPU limit unmeasured;
hood-on-hair flaky (#239, #251). Rendering moves to real strands in FR8, which is now an rc.1 blocker (full cut,
Dec 14).

### 2.11 Cloth engine (VBD + ZOZO) and pattern window - Built

Docs `docs/CLOTH.md`, `docs/GARMENT_PARITY.md`. Our patched ZOZO build is the core backend, VBD the fast one;
pattern window C1-C4 done. Open: #221 ZOZO CUDA fold test (cloth owns), straps triggered by a hand, snaps on
VBD, tearing, two-way cloth vs debris; pattern leftovers (collar/hood pairing, sleeveless armholes, trace holes,
export all sizes).

### 2.12 Smoke and fire, destruction, gates - Built

Docs `docs/PYRO.md`, `docs/DESTRUCTION.md`, `docs/GATES.md`. Gas: sparse 8^3 tiles, MGPCG, combustion, mass kept
(Gas Domain v2, PR 334); look approved in Cycles, to be re-judged in Orrun Render for rc.1. Destruction D1-D5. Pod crash gate 19/19; pod-heavy gates nightly on
the local 4090, stills judged; the hero crash scene is parked (single-frame tests only).
- Next (safe): pyro tile bookkeeping, Leapfrog Flow Maps (MIT), shaping operators, upres; destruction leftovers
  (plate tearing, sheet contact, bond filtering, hinge limits). Solver-to-field bridges wait for U3.

### 2.13 Sparse and sleeping solvers - Paused

Doc `docs/SPARSE_SOLVERS.md`. Next when resumed: one clean 4090 pod-crash-gate run; ZOZO frame skip; SPH hash
grid sized by particles; gas domain per region.

### 2.14 Release, Windows app, components - Active (pre-release)

Docs `docs/WINDOWS_APP.md`, `docs/COMPONENTS.md`, `docs/RELEASES.md` (PR 360). Version source
`src/orrunfx/__init__.py`; a `v<version>` tag on main runs the release job (installer, SBOM, sigstore bundles,
SHA256SUMS; `-rc` = preview channel). Code signing on hold (owner): the preview ships unsigned and says so.
Open: licence audit and third-party notices, clean-machine install test, Nuitka later. See PRE_RELEASE.md.

### 2.15 CI and test infrastructure - Built, self-healing

Docs `docs/TESTING.md`, `docs/AGENT_WORKFLOW.md`. CI doctor, path filters, test impact selection, lockfile,
SHA-pinned actions, Rust checks and fuzzing, SBOM/attestations, ruff + ty ratchet. Merge queue: owner "maybe".

### 2.16 Review backlog (first deep review, Dec 13) - Mostly done

`docs/handoff/BACKLOG.md`. Phases 1-3, 5-7 merged; phase 4 crash-safe writes merged (PR 344). B15-B17 and B19 merged
(PR 363, sims in their own process by default, kill test in CI on the CPU and on CUDA in gpu-tests). B12, B14 deferred; B43, B52 later. Declined by the owner (don't raise again): secrets Environment,
outside-collaborator workflow approval, separate runner account.

### 2.17 AI, agents, live link - Built

In-app MCP host with shared undo, Agent panel, image tools, sim health, progress events (PRs 81, 103, 109). Open:
MCP/command API version + deprecation path (pre-release 2.4), verified clients per release, help cards shared
with the agent skill (N3 adds node help cards).

**Next: AI agent control** (owner, Dec 16, 2026; roadmap only, not rc.1 scope). An AI agent should be able to drive
the whole app well: the MCP server exposes the full command layer with clear, generated docs; a render-and-inspect
loop lets the agent see its results (viewport and film stills, AOVs, scene state); every agent edit is one safe undo
step. Starts with an assessment of how well an AI can drive the app today (tasks it can and can't finish, where the
docs or tools fall short), which sets the phases.

### 2.18 Liquids, grains and scale (roadmap phase 4) - Built

Shipped since Dec 14: FLIP water, MPM sand, snow and mud, open water, sims without domain boxes. The plan was:

FLIP/APIC, Adaptive Phase-Field-FLIP, MPM (sand, snow, mud), CPU/tiled paths beyond 24 GB; parity "Add" items.
Gate: pod skids through mud and shallow water. New solvers write the field through U3 when that lands.

### 2.19 Storm, lightning, presets, space (roadmap phase 5) - Partly built

Shipped since Dec 14: weather, wind and vortex forces, lightning, star sky, black hole. Planets from orbit are not
started. The plan was:

Storm wind, rain, clouds, lightning, spell presets, differentiable art direction, floating origin, nebula/planet/
star nodes. Gates: full crash shot; space flyby. Rendered in Orrun Render once promoted.

### 2.21 Asset browser (Library panel) - Done (PR 633)

One Library panel for node assets, materials/presets, characters, garments, grooms, HDRIs/lighting presets, scenes
and caches: thumbnails, search, tags, versions pinned per scene, "where used", drag and drop, publish and `.orrunlib`
bundles, code-mode API, licence badges. One PR, about 8-10 agent days. Plan: `docs/plans/asset-browser.md`. Added
2026-12-21 (owner: wants the app to feel polished); builds on node assets (`core/assets.py`), scene composition and
the UI bible benches. First step toward the "publish + path resolver" item of the pipeline-readiness review.

### 2.22 Later and research items (added 2026-12-21, owner asks; none scheduled)

- **Neural unified field (research only, "investigate, not now"; owner 2026-12-21 04:20 UTC):** study a learned field
  F(x,t) -> sdf, colour, material, density, velocity, temperature over our bricks. Solvers stay as they are. Ties to
  the parked neural-bricks finding (shape codes decode 22-42x slower per ray). Output: a research note with a go/no-go,
  no product code.
- **Voice-over by voice conversion (later):** one trained voice from any actor, run locally. Candidates: RVC, Seed-VC,
  OpenVoice; re-research the best model and licence when that stage comes (free tools only, `components.toml` entry).
- **Weather and storms (shipped, PR 609):** planned in the seamless-sims plan (`orrun-fx/sims/seamless/PLAN.md`, PR 3 of 3): a moisture
  layer on the gas solver (vapour, cloud, rain; Thunderscapes-style), cloud shader, wet ground; tornado/hurricane as
  authored vortex forcing; lightning later. Extends 2.19.

### 2.20 Paused or frozen

| Track | State | Resume point |
|---|---|---|
| Physical sound engine | Paused (about Dec 26) | Branch `claude/project-thread-4ykood`; owner's tinfoil pacing/tone pick first |
| Film audio models | Built, components hidden | B12 pinning when sound resumes |
| Preferences window | Paused | P2 full-window page, P3 keymap editor |
| Orrun Drape (neural cloth preview) | Paused | Branch `claude/project-thread-ivxh3d`; nightly data on the 4090 (tell the owner first) |
| AI character painter | Waiting on the bake-off | Will write the character plan's paint layers, never replace the biophysical skin |
| InsideOut (Blender add-on) | Frozen | Nothing to do |

---

## 3. Held and dropped (check new work against this before starting)

**Held** (waits on the unified field so nothing is built twice): Rust mesh LOD work (mesh bucket prep, streamed
mesh attributes, GL buffer reuse); field modelling F7; new field-to-solver bridges (sim-contact welds, rigid or
ZOZO vs fields, moulds) until U3.

**Dropped** (owner, Dec 14): splat viewport and weak-GPU splat fallback; splat storage, LOD, levels and streaming
work; splat-only renderer features (S2b and later); splat hair; field modelling F5 (splat output); character
Splat S3/S4; anything that only serves a temporary path.

**Safe to build:** Stage UI, CI/security, Rust hardening, cloth and pattern, hair, rig and animation, gas and
sparse solvers, renderer core, USD/VDB export, node networks, hands-on modelling.

---

**Added since Dec 14 (owner):** compositing stays in Blender; cloth as field models is on hold (Dec 21); no more
blend-grafting of body geometry until there is a new approach (Dec 21); no more finger-only look work (Dec 19);
renderer speed work is closed (Dec 21).

## 4. Open decisions (owner's call)

1. FR7 hero and finger gates: weekly regression check since Dec 18 (owner), not an rc.1 blocker; the finger gate
   and head-skin judges are the look bar.
2. U3, U5, U6 go.
3. Vael's "no manual save, history ribbon" as app-wide work.
4. Which AI painter route wins the bake-off; sound tinfoil pick; merge queue ("maybe").

While the owner is away, calls that would need them go to a judge round and its advice is taken (owner, Dec 14),
except the release tag (only when every blocker is green). Nobody runs gates by hand: they run in CI (owner, Dec 14).

---

## 5. Proposed, not approved: gaps found by the feature panel (Dec 23)

Three judges (a Blender veteran, a film art director and a storyteller's view) read the code and docs; they did not
run the app. Nothing here is scheduled until the owner picks it. Order is the panel's merged ranking.

**Picked by the owner, Dec 23, 8:29 PM Pacific: one short test clip.** A dressed girl stands, looks up and says one line
with sound. Built as app features ([PEOPLE.md](../PEOPLE.md), plan [talking-character.md](../plans/talking-character.md)):
it covers the part of gaps 1, 2, 3, 4 and 5 that the clip needs. Still open there: outfits on any character, long hair,
"walk to" and the like, sound while the timeline plays, and buttons in the app.

1. **Dressed people:** a clothes and hair tray on any character (`dress` exists as a command with no app button).
2. **Children:** an age setting for the body.
3. **Faces:** expressions, blinking, eye aim, lip-sync from a voice file.
4. **Ready motions:** shipped free clips, plus "walk to", "sit on", "turn to".
5. **Voices and sound** in the app, on the timeline and in the movie.
6. **A story out of shots:** a strip of shots across scenes, titles, subtitles, one video. Editing only.
   **Built** (Render > Story, docs/STORY.md).
7. **Things and animals to place:** free (CC0) props and creatures in the Library.
8. **Attach and group:** parenting (including to a hand), groups, multi-select.
9. **Night sky and simple movement:** a moon and stars in the sky settings; "animate move" from A to B.
10. **Game windows that belong to a character:** follow them, face the camera, edit rows as a table.

Also proposed: asking for changes in plain words inside the app, a cast sheet that keeps characters and their
window stats the same across scenes, and ready-made story starter places.

The panel's advice: hold further simulation, effect and cinema-format depth until one test clip works, in which a
dressed girl looks up and says one line, with sound.
