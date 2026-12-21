# Sims: re-sim from the edited frame, and smoke and sand without a box (one PR)

Thread "Sims: build the shared sim cache and boxless sims", 2026-12-21. Research behind it: project files
`orrun-fx/sims/seamless/` (PLAN.md rev 2, research A-H, review-sanity) and `orrun-fx/sims/cache-boxless/`
(review-A-flaws, research-B-opensource, research-C-papers), `orrun-fx/sims/boxless/BRIEF.md` (revision part).

## Goal
1. **An edit re-sims only from the first frame it changes.** Today any edit throws the cache away and the sim starts
   at frame 0 (`Engine.bake` via `_same_scene`, the app's play process deletes `play.orc`). After this PR the sim
   carries on from the newest checkpoint before the first frame the edit affects, and every frame before that stays.
   All solvers already share one clock (`coupling/scheduler.py`) and one cache file per run; this keeps that.
2. **Smoke and fire without a box** (B2b): a Gas Domain in open mode grows tiles wherever smoke, heat or fuel goes,
   with no outer walls; its closed sides become wall planes.
3. **Sand, mud and snow without a box** (B1): an MPM Domain in open mode keeps a hash of the blocks the material
   touches instead of a dense table over a box; the ground stays, the side walls go.
No box mode is kept (owner, 2026-12-21 14:50 UTC: "I've made nothing so you don't need to fix for it"): every gas
and MPM domain is open, old files included; no format bump, the saved test scenes stay for their node versions and a
new one (`tests/data/scenes/format19-open-smoke-and-sand.orrun`) covers the open sims.
4. **A hook for animation** (rigging thread, owner-approved 2026-12-21 16:06 UTC): a `Clip` interface (evaluate and
   analytic velocity at any sub-frame time, pure) and dirty sources that report changed frame ranges per channel,
   so the rigging build plugs its animation core into the cache.

## Scope
### A. Cache (re-sim from the edited frame)
- `core/simcache.py`:
  - `first_changed_frame(old, new, fps, end)`: compares two scene dicts (render and lighting ignored, as today).
    Same: None. Differences only in time-varying inputs: the first frame whose evaluated input differs, found by
    evaluating both sides per frame (graph `anim`/`expr` channels through core/animation.py; animated box keys,
    pin paths, character pose keys, release times, gas/liquid source start/end). Anything else, and characters with
    `activation="motion"` (effort solved over the whole key range), and any `expr` that reads `noise`/`ch()`: frame 0.
    The state at frame f comes from stepping (f-1, f]; a change of inputs at time t first shows at frame
    ceil(t*fps), so the newest checkpoint that stays valid is c <= that frame - 1.
  - `sim_key(scene)`: hash of the sim-relevant scene dict, app version and backend, written beside the cache
    (`.scene.json` gains it) so a new build or another backend never resumes an old checkpoint.
- Checkpoints every K frames (default 10, `ORRUNFX_CHECKPOINT_FRAMES`) as well as the 30 s rule, with a byte
  budget: K doubles while one checkpoint costs more than ~10 % of the sim time of K frames, so big smoke does not stall.
- `framecache.truncate_after(path, frame)`: Python-side scan, cut the file after the last commit of `frame` that holds a
  checkpoint (duplicate frames after a crash resume are handled: the last such commit wins), only with no writer open.
  ORC1 records unchanged, Rust twin unchanged. `CacheRecorder` resets its checkpoint memo and statics after a cut.
- Restore keeps the edit: `checkpoint.restore` gains `keep=` paths; solvers name their scene-derived arrays
  (`static_state()`), which keep the new build's values instead of the checkpoint's. Activity (view-based freezing)
  state is never restored and is reset on resume.
- `Engine.bake` and `Engine.resim_from(old_scene)`, the play process (`livesim` "load" gains `resume_at`) and
  `app/worker._live` use it: an edit cuts the cache at c and resumes; frames after c are dropped and re-cooked.
- MPM resume made bit-identical (the adaptive-substep inputs are saved with the checkpoint).
- Not checkpointable solvers (ZOZO, NeDO) keep today's behaviour (frame 0) and the stats say why (`resim_from: 0, reason`).

### B2b. Gas without a box
- Every domain is open: tile coordinates are signed and unbounded (hash index from B2a), only closed sides are
  walls (at `lo`/`hi`, ground at `lo.z` for "-z"); open sides have no end.
- Awake margin `pad` 2 tiles on the Gas Domain (G1 measured: 1 tile bent the plume top 3.5 %); tiles that fall below
  every channel's threshold sleep and their sums go to `lost` per channel; `max_tiles` budget (warn once, stop
  growing, never crash).

### B1. MPM without a box
- A GPU open-addressing hash of 64-bit block keys replaces the dense block table (slots stay first-come: P2G is
  fixed point, so slot order never changes a bit); the ground plane when `ground`, no domain walls (tanks and test
  rigs use static boxes, `wall_boxes`), `kill_below` height (particles under it stop and leave the grid,
  `MpmCore.gone`), `max_blocks` budget: the pool grows as before up to it, then the frame stops with an error that
  names it and the particles as they were.

### Format, docs, CI
- No format bump (no box mode). New corpus file for the open sims; new domain params have defaults.
- docs: CACHE_FORMATS.md (cut rule, duplicate frames), SCENE_FORMAT.md, PYRO.md, MPM.md, SPARSE_SOLVERS.md.
- tests.yml `where` patterns checked for the new modules. No new outside tool (no components.toml row).

## Out of scope
Retime/sub-frame interpolation, new codecs (ZFP, deltas), a Rust truncate, a new timeline stale bar (frames after the
cut are simply gone until re-cooked), Sim Scene node, grid-level MPM/FLIP/gas coupling, weather, a shared simkit
block-hash module extracted from gas and MPM (later, when liquid moves to it), int64 positions (open domains reach a
few km from the origin with float32; documented), per-region separate pressure solves, cloth as field models.

## Acceptance (automated; CPU or lavapipe unless marked)
- **C1** `first_changed_frame` unit table: render-only edit None; graph key moved at frame 30 -> first differing frame;
  expr edit; animated box key (seconds) edit; static param edit -> 0; motion-activation character key -> 0.
- **C2 edited resume equals a fresh run, byte for byte** (repeatable on): animated box pushing rigid boxes, gas plume
  with a timed source, MPM sand: run A to 40 with K=10, edit a key at frame ~25, resume; frames 21..40 equal a fresh
  run of the edited scene; frames 0..20 untouched in the file; frames re-cooked = 40 - c.
- **C3** cut safety: cut, record on, cut again, resume: no CheckpointError; a file with duplicate frames cuts right.
- **C4** play process: `load(..., resume_at=c)` continues at c and its frames equal C2's.
- **C5** checkpoint budget: K grows when a checkpoint is slow (fake clock).
- **M0** MPM sand and snow resume bit-identical to a straight run.
- **G0** open gas == boxed gas (field hash) on index-gate scenes whose smoke stays inside the old box with open sides.
- **G1** open plume, pad 1 vs pad 8 reference: plume top within 2 %, mass within 1 %, width at half height within 5 %.
- **G2** culling: total mass + lost_mass constant to 1e-4 relative with no sources.
- **G3** two plumes 1 km apart run, active tiles = sum of the singles.
- **G4** `max_tiles` hit: warning, no growth past it, no crash.
- **B1a** open MPM == boxed MPM (positions bit-identical) for a sand column well inside the old box.
- **B1b** two sand piles 1 km apart run (boxed refuses it); blocks = sum of singles.
- **B1c** a particle shot down passes `kill_below`, leaves the grid; other particles bit-identical to a run without it.
- **B1d** `max_blocks` hit: error names the budget (or pool grows), no lost particles.
- **F1** the new saved scene: smoke rises out of the gas domain's top and sand runs out past the MPM domain's sides.
- **H1** the animation hook: a dirty source decides its part's first changed frame; `verify_clip` catches impure
  evaluation and a velocity that is not the derivative.
- GPU (MoonHome, pinned, once): G0/B1a speed of open vs boxed within 1.10x on the 4090/4080 bench scenes.
- Fresh-subagent verify against this file; result in the PR.
