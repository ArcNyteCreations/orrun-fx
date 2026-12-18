# Tracks: state, open PRs, next steps (as of Dec 14, 2026, 10:30 AM Pacific)
> **Stale snapshot (Dec 14). Current state: START_HERE.md and STATE.md.**

The short working view for threads. The full plan, with the history of each track, is
[ROADMAP_FULL.md](ROADMAP_FULL.md); the pre-release candidate is [PRE_RELEASE.md](PRE_RELEASE.md). Times are
Pacific. Check `gh api "repos/ArcNyteCreations/orrun-fx/pulls?state=open"` for the live list, and look for an open PR or
branch with a track's title before starting the same work (one writer per area).

## Direction (owner, Dec 14: "No more temp tech, we're locked in")

- One **unified material field** per object (sparse 8^3 bricks: distance, edge data, BC tiles, channels,
  layers, instances) read and written by modeller, solvers and renderer.
- **Orrun Render traces bricks directly**, real-time (1080p30 on the 4090) and film quality (replaces Cycles).
- **Splats are import/export only.** No splat viewport, fallback, storage, LOD or look work. **Hair = strands.**
- Priority: **1 renderer, 2 node networks, 3 hands-on modelling and rigging, 4 characters on bricks**;
  alongside: unified field U1-U3 and the 0.1.0-rc.1 pre-release.
- **rc.1 includes the renderer and the field, all the way to the finger gate** (owner, Dec 14, 10:20 AM): U1 + U2
  in the app, Orrun Render FR3-FR9 promoted into the app, characters on bricks C1-C6, FR7 hero and finger gates
  before the tag. See PRE_RELEASE.md 2.7.
- Check new work against "Held and dropped" below before starting a thread.

## In flight

| Track | Work | PR / state | Next step after it lands |
|---|---|---|---|
| Renderer | FR3: read U1 stores, edge cells, facing-frame normals, judge asks (cubic magnification, hero tiles, Cycles FLIP per region) | Renderer thread, waits on PR 354 | FR4 brick-glued light caches, denoiser, motion vectors |
| Unified field | U1 brick store | **PR 354** | U2 PR (branch `claude/project-thread-nbemfu`, built) |
| Unified field | U2 views from bricks (quads, particles, strands, export splats, deform views, Field Views node) | Built, PR after 354 | U3 needs the owner's go |
| Node networks | N4 for-each, repeat and simulation zones, Bake | **PR 371** | N5 forces, gas microsolver, particle ops |
| Rigging | R1 mechanical rigs (Rig mode, joints, linkage solver, Physical mode) | **PR 367** | M2 poly cage |
| Characters | Photoreal humans on bricks; C0 done (PR 307) | Plan done, judge round taken | C1 stores + skin channels after U1/U2 merge (rc.1 blocker) |
| CI | Green main for pre-release (#259, #221, flaky triage) | **PR 368** | One full run of every workflow on one commit |
| Release | 0.1.0-rc.1 version, tag release job, update check, candidate components | **PR 360** | Licence audit, notices, clean-machine test |

## Per track: where to read, what's next

### Orrun Render (priority 1) - `experimental/orrun-render/`, notes `notes/renderer-*.md`
- **Isolation rule:** own package `orrunrender`, own `renderer-*` workflows, nothing in the app imports it, until
  the owner promotes it (after the FR7 gates; promotion is an rc.1 blocker). Thread prefix "Renderer:". The renderer thread owns `RENDERING.md` and its notes.
- Field plan https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7, note `notes/renderer-field.md`. Phases: FR0 CPU
  reference (PR 348), FR1 GPU field hits (PR 351), FR2 tile materials (PR 355), **FR3** U1 reader + edge data
  (active), FR4 brick-glued caches + denoiser + motion vectors, FR5 viewport from bricks (no splat fallback),
  FR6 film mode (biophysical skin channels, hit-time detail displacement, SSS, volumes, EXR), FR8 strand hair,
  FR9 posed bodies via shell maps, FR7 = hero gate + finger macro gate (last).
- Benches: `renderer-bench` label on a PR runs on the 4090 (or a pod). Phase PRs auto-merge on green.
- Dropped: S2b and every splat-only feature, splat hair. Queued with the owner's go only: Open4DGS importer
  (import only, check MIT vs AGPL parts), `UsdVol.ParticleField` splat import/export. No NVIDIA ovrtx.
- Don't retry (measured failures): cache as a per-path control variate, clamping cache-update rays, mean-of-ratios
  view weighting. Details in the notes.

### Unified material field - `docs/UNIFIED_FIELD.md`
- The U1/U2 threads own the status lines here and in UNIFIED_FIELD.md.
- U0 done (PRs 330, 335, 347): brick budget <= 1.5 KB memory / 3.5 KB disk; colour = 4x4 BC7 tiles per brick and
  facing. U1 (PR 354): ~700 B a brick in memory, ~900 B on disk with colour, roughness/metal and normals; edge
  cells for sharp features; `orrunfx.stream/1` kind "bricks". U2 built: 2.4-2.7 us a splat, quads 2.4 us, posing
  0.3 us.
- U3 solvers write back (replaces FS2/pyro/destruction bridges), U5 neural codes (only if the detail recipe falls
  short), U6 field language: each needs the owner's go.

### Node networks (priority 2) - plan https://claude.ai/artifact/XYKBHWqpATYNxBzzSpPJNh
- N1-N3 done (PRs 349, 353, 352; scene format 8). N4 in PR 371. Next for-each/repeat/simulation zones + Bake, N5 forces / gas
  microsolver / particle operators, N6 bundles and closures. One graph with nested networks (no contexts).
- Gotchas: scoped Qt enums in new files (ty ratchet); `tests/app/ui_lint_baseline.json`; menu items in Title Case.
  N1 review fixes are commit 5f76ba3 (branch `claude/project-thread-pc29rd-n1fix`): cherry-pick into the next
  phase branch.

### Hands-on modelling and rigging (priority 3) - plan https://claude.ai/artifact/Fotk7inQpeS5NvnXEUg3EH
- Order: M0 (PR 350) and M1 Edit mode (PR 364) done -> R1 mechanical rigs (PR 367) -> M2 poly cage -> R2a bones/weights ->
  M3 character sculpt (after U1 and C1; replaces F8) -> R2b -> R3 creature plan editor -> M4 power tools.
- The plan doc's "Decisions" section wins over earlier sections. Element selection = its own orange token.

### Characters on bricks (priority 4) - plan https://claude.ai/artifact/2HPx6Gji7bPRBf5MeNPWx4
- C0 PR 307 merged -> C1 stores + skin channels (melanin stored, Lab derived; BC6H tiles, dE < 0.5) -> C2 detail
  recipe + baked finger -> C3 shell posing (FR9) -> C4 strand hair (FR8) -> C5 live blood -> C6 finger gate (FR7).
- Code today: `packages/splatchar` (`pip install -e packages/splatchar`), `docs/characters/`. Splat S3/S4 and Poly
  P2-P4 are dropped; characters ship mesh output in rc.1, then move to bricks.

### Stage UI and Gamma - `docs/UI_DESIGN.md`, `docs/WORKSPACES.md`, notes `notes/stage-ui*.md`
- Gamma bible (owner approved) https://claude.ai/artifact/An3hbwe3XqMFW4WWgeLUeS. Phases 1-4 merged (PRs 333, 340,
  356, 358), 5-7 merged (PR 359). Tokens only from `theme.py`; `test_ui_lint`; names in `app/names.py`.
- Next: deep judge round on the candidate build, Classic dead code (B43), in-view sim toggle (off by default),
  big-mesh repaint cost. Screenshots after every UI-changing merge (1366 and 1920, 2x for the owner).
- Local GL tests: see SETUP.md. Run each MainWindow test id in its own process in the container.

### Field modelling - `docs/FIELD_MODELING.md`
- F1-F4b and FS1-FS6 done. **F6** clean quads built (Field Quad Remesh); **F6b** regular quads next. F7 held; F5 dropped; F8
  replaced by M3; field-to-solver bridges wait for U3. Field tools show as a shelf "Fields" tab in Model.

### Anatomical rig and animation - `docs/characters/anatomical-rig.md`, `docs/ANIMATION.md`, notes `notes/rig-*.md`
- A1-A8 done (A8 part 3 = PR 307). Next: mapping saved with the character, GPU limit checks, then A9
  layered body query (`BodyQuery.query`, `body_query_point`) and A10 wounds. Open: knee > 95 degrees flip,
  heavy-body gate. Speed warnings parked (owner: rabbit hole).

### Hair - `docs/HAIR.md`
- H1-H8b done. Rendering as strands comes with FR8. Leftovers: Smooth strokes not cached, 2M-fibre GPU limit
  unmeasured, hood-on-hair flaky (#239, #251). Strand rendering (FR8) is an rc.1 blocker.

### Cloth - `docs/CLOTH.md`, `docs/GARMENT_PARITY.md`
- VBD + our ZOZO build; pattern window C1-C4 done. Cloth owns #221 (ZOZO CUDA fold test, a pre-release blocker).
  The cloth engine and the pattern UI are separate areas; don't change solvers from UI work.

### Smoke and fire, destruction, sparse solvers - `docs/PYRO.md`, `docs/DESTRUCTION.md`, `docs/SPARSE_SOLVERS.md`
- Safe to build: pyro tile bookkeeping, Leapfrog Flow Maps, shaping ops, upres; destruction leftovers. Sparse
  solvers paused. Pod-heavy gates (`pyro-look`, `pod-crash-gate`) run nightly on the local 4090; a judge round reads their stills.

### Compiled core (Rust) - `docs/NATIVE_CORE.md`, `docs/PERFORMANCE.md`
- Hardening only: B52 candidates (VDB, OBJ) once golden-byte tests exist; B50 abi3 wheels. Splat LOD/levels
  dropped; mesh LOD work held (the viewport moves to bricks in FR5).

### Release and installer - `docs/RELEASES.md`, `docs/WINDOWS_APP.md`, `docs/COMPONENTS.md`
- PR 360: version in `src/orrunfx/__init__.py`, tag `v<version>` runs the release job. The tag is pushed only when
  every PRE_RELEASE blocker is green on one commit (owner's go, Dec 14).

### AI agent control (roadmap, not rc.1) - `docs/handoff/ROADMAP_FULL.md` 2.17
- Owner, Dec 16: an AI agent should drive the app well. MCP server over the full command layer with clear docs, a
  render-and-inspect loop so the agent sees results, safe undo. First step: assess how well an AI drives the app today.
- Owner, Dec 18: the way forward is "code mode" (typed Python API + search/run_script MCP surface, Monty sandbox,
  one undo step per script, pictures back). Plan: `docs/plans/ai-code-mode.md` (phases A0-A4, about 6 agent days).

### Paused or frozen
- Sound (about Dec 26), Preferences window, neural cloth, Paint, AI painter (bake-off), InsideOut (frozen).

## Held and dropped

- **Held:** Rust mesh LOD (mesh bucket prep, streamed mesh attributes, GL buffer reuse); field modelling F7; new
  field-to-solver bridges (sim-contact welds, rigid or ZOZO vs fields, moulds) until U3.
- **Dropped:** splat viewport and fallback, splat storage/LOD/levels/streaming work, splat-only renderer features
  (S2b and after), splat hair, F5 splat output, character Splat S3/S4.
- **Safe:** Stage UI, CI/security, Rust hardening, cloth/pattern, hair, rig/animation, gas/sparse solvers, renderer
  core, USD/VDB export, node networks, hands-on modelling.

## Open decisions (the owner's; while the owner is away, a judge round decides and the call is logged as a file in decisions/)
- Orrun Render promotion (FR7 hero gate, blind A/B).
- U3, U5, U6 go.
- Vael's "no manual save, history ribbon" as app-wide work.
- Merge queue (org-owned repo + Team plan): "maybe".
