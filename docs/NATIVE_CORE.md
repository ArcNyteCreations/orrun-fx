# Compiled core (Rust)

Orrun FX stays a Python app: Qt (PySide6) for the UI, Warp kernels for the GPU and the sims, Python for
scripting, nodes, agents and MCP. The compiled core is a small Rust library beside it, for the CPU loops that
Python and numpy do badly. It lives in `native/orrunfx-core` and is imported as `orrunfx_core`. Python code
never imports it directly: it goes through `orrunfx.core.native`.

Why, and why Rust: the profiling study (Dec 12, 2026,
[Compiled core study](https://claude.ai/artifact/N6Q4EXgUt5xPhnaFD4YeNQ)) found most slowness came from bugs
and from slow Python habits, not from the language. Sims already run as compiled kernels. The clear win
for compiled code is CPU geometry work (attributes, primitives, topology), where Rust beat well-written numpy
by 2 to 8x. Rust was chosen over C++ for its bindings (PyO3 and maturin make one `abi3` wheel per OS for
Python 3.11 and up), its plain Windows build, and its memory and thread safety. If we ever need a C++
library (OpenSubdiv, OpenVDB tools), wrap it with the `cxx` crate inside this core, not with a second
binding system.

## Rules

- **Every kernel has a numpy twin** in `orrunfx/core/native.py`, and both give the same bits: the same
  operations in the same order, with no fused multiply-add (Rust never contracts `a * b + c` on its own).
  `tests/core/test_native.py` compares them with `np.array_equal`.
- **Twin tiers.** `native.TWINS` lists every kernel, the wrapper that runs it and its tier:
  - *same bits* (the rule above): the twin is the fallback and the reference. All kernels but the few below.
  - *within rounding*: the twin is a fallback that agrees to float rounding, not bit for bit, and its test
    says what "close" means. `splat_levels` (sums in another order, Jacobi eigen solve; "Splat levels"
    below) and `sdf_eval` (field programs: the recipe rotates with a BLAS matmul and sums with einsum, whose
    order depends on the CPU, so no fixed order gives its bits; "Brick core" below) and `cliff_cut` (terrain cliffs: the twin turns points with a BLAS
    matmul and mixes 32-bit grid values into 64-bit sums a whole array at a time; they agree to 1e-6 m). A new kernel joins this tier only when same bits would cost its speed, and says why here.
  Twins run only where `native.twins_allowed()`: in tests (pytest loaded, or `ORRUNFX_ALLOW_TWINS=1`, which
  tests/conftest.py sets for the worker processes a test starts) or when `ORRUNFX_NATIVE=0` asks for them.
  Anywhere else a missing or too-old wheel raises `NativeCoreMissing` at the first kernel call (owner 2026-12-21:
  no silent 10x-slow fallback outside tests; a hand-made render venv without the wheel cost hours).
- **Python reaches a kernel only through its wrapper**, which decides with `native.wants(name, use_native)`
  (`has(name)` by default), so an older wheel without a new kernel runs the twin (in tests) or raises
  `NativeCoreMissing` (elsewhere), not an AttributeError.
  `tests/core/test_native_twins.py` checks that every `_core.<name>` in the source is in `TWINS`, that the
  type stub `native/orrunfx-core/orrunfx_core.pyi` names it, and that each wrapper still answers under a core
  missing that one kernel.
- **Tests work without the build; the app does not.** `native.available()` is false when the wheel is missing, and
  `ORRUNFX_NATIVE=0` forces the twins. A Windows venv gets the prebuilt wheel from release
  `core-wheel-<git tree hash of native/orrunfx-core>` (`pip install` the `.whl`). The main CI jobs run without the wheel, so the twins stay tested; the
  `Compiled core` jobs build it on Linux and Windows and set `ORRUNFX_REQUIRE_NATIVE=1`. Until wheels are
  published for every platform (B50: abi3 wheels for manylinux and macOS arm64), source and pip installs run
  the twins, 2 to 30x slower for LOD and splat work, and without stdlib zstd (Python 3.13) the frame cache
  writes raw. So no feature may require the core, except the ones under "Compiled only"; build it with
  `maturin develop` (below) for full speed.
- **CI and render jobs require the core.** GPU, look, render and character jobs build it with
  `.github/actions/native-core` right after their install step (it downloads the prebuilt Windows wheel that
  `core-wheel-windows.yml` publishes per core source tree, else builds; the Obelisk PC has no Rust), which also sets `ORRUNFX_REQUIRE_NATIVE=1`: with
  that flag a missing wheel is an `ImportError`, not a silent numpy fallback (a head scan ran 10-20 minutes that
  way). `ORRUNFX_NATIVE=0` is the explicit opt-out. `tests/cloud/test_native_core_required.py` fails a workflow that
  installs the app without the action unless it is on its `TWINS_ON_PURPOSE` list (test shards, UI jobs). Heavy loops
  that still have no kernel: docs/audit/NATIVE_AUDIT.md.
- **Compiled only** (owner decision 2026-12-15): Sculpt mode's brushes (`SculptStroke`, `sculpt_correction`,
  `sculpt_correction_stats`, `sculpt_changed`; docs/SCULPT_MODE.md "On bricks") have no numpy twin. They are
  listed in `native.COMPILED_ONLY`; without the core the mode says so and does not open, the commands refuse
  with a readable error. The same goes for `fbx_scene` (ufbx, the FBX reader; docs/INTERCHANGE.md): every other format
  works without the core. Without it `tests/sculpt`, `tests/app/test_sculpt_mode.py` and the FBX tests skip (the `Compiled core` job
  runs them).
- **A kernel earns its place with a number.** It must be at least 1.5x faster than its numpy twin on
  1M elements (`test_phase1_gate_native_beats_numpy`; the limit fails only nightly, like every speed limit).
  If plain numpy is as fast, keep only numpy. A new kernel adds its case to `native/orrunfx-core/bench/kernels.py`
  and passes `--gate 1.5`; the script reprints the table below (rerun it rather than copying numbers by hand).
- **Release the GIL for long loops** (`py.detach`). Then the UI thread keeps drawing while geometry cooks.
- **Check input and raise `ValueError`.** Never panic across the boundary: every `#[pyfunction]` body runs
  through `guard` (a panic becomes ValueError; pyo3's PanicException is a BaseException that `except
  Exception` misses), and every size a caller or a file gives goes through `count` (overflow) and `filled` or
  `try_reserve` (in Rust a failed allocation aborts the whole app). `tests/core/test_native_boundary.py`.
  Under Linux overcommit a size that reserves but can't be backed can still end in the OOM killer, so a size
  read from a file is also capped against the file's own length.
- **Don't hold a live buffer across `py.detach`.** rust-numpy's borrow checks cover Rust borrows only: while
  the GIL is released, a Python thread writing the same array is a data race (torn values). Wrappers pass
  arrays their caller owns for the call; never hand a kernel a buffer the UI or a stream thread is writing,
  copy it first. `segment_reduce_into`, `unit_rows` and `concat_*` write into the caller's array.
- **No `unsafe`.** If a library ever forces it, it needs a `// SAFETY:` note and a review.
- **The core is CPU-side.** GPU work stays in Warp kernels. When the core needs a Warp array, it reads it as a
  numpy view (CPU) or receives its pointer (`__cuda_array_interface__`); it does not launch CUDA.

## Build

```
pip install "maturin>=1.9,<2"
maturin develop --release -m native/orrunfx-core/Cargo.toml   # into the active environment
maturin build --release --locked -m native/orrunfx-core/Cargo.toml -o dist-native   # a wheel
```

You need a Rust toolchain from rustup (stable). The PC runners need it once, or they can install the wheel
that the `Compiled core / windows-latest` job uploads. The Windows app build (`windows-app.yml`) builds and
installs the wheel before PyInstaller, and `orrunfx.spec` freezes it in (about 1 MB). The installed app's
`--self-test` report says which kernels run (`checks.native_core.compiled`).

### Checks and fuzzing

CI's `rust` job (tests.yml) runs on every PR that touches `native/`: `cargo fmt --check`, `cargo clippy
--all-targets -- -D warnings`, `cargo test` (the crate is also an `rlib` for this), `cargo deny check`
(`deny.toml`: RustSec advisories, licences that fit GPL-3.0-or-later, crates.io only) and libFuzzer. Builds
use `--locked`, so `Cargo.lock` is what ships. The Rust release is pinned in `rust-toolchain.toml` (CI's
`toolchain:` inputs must match it, `tests/cloud/test_rust_toolchain.py`); fuzzing uses a dated nightly.

Fuzz targets live in `fuzz/` and call pure-Rust entry points in `orrunfx_core::fuzzing`. `cache_scan` feeds
arbitrary bytes to the frame cache scan (a crash-damaged or foreign `.orc`); its first run found that a
payload length near 2^64 overflowed the record end (now saturating). New readers of untrusted bytes get a
target there, with a seed in `fuzz/seeds/<target>/`. `cache_records` writes fuzzer-chosen records with valid
checksums, so hostile headers get past the CRC, and checks the scan returns exactly the well-formed ones.
`cache_read` goes through `CacheReader::read` as well: well-formed, checksummed array parts with fuzzer-chosen
`raw`, `row0`, `shuffle`, codec and payload (plus raw bytes), and every array must decode to exactly the size its
checked headers add up to or be refused (backlog B10's caps; 177K runs, no finding, on its first 2 minutes).
`fbx_load` reads arbitrary bytes as an FBX file with the settings `fbx_scene` uses.

```
rustup toolchain install nightly-2026-12-13 && cargo install cargo-fuzz --version 0.13.2 --locked
cd native/orrunfx-core && cargo +nightly-2026-12-13 fuzz run cache_scan fuzz/seeds/cache_scan -- -max_total_time=60
```

## Kernels

| Kernel | Used by | 1M elements: Rust vs numpy twin |
| --- | --- | ---: |
| `transform_points` (optional mask) | Transform Geometry (P, v, N) | 3.9 vs 33.7 ms |
| `unit_rows` (optional mask, in place) | Transform Geometry normals | 2.1 vs 30.4 ms |
| `any_out_of_range` | `Geometry.add_prims` | 1.1 vs 3.1 ms |
| `segment_first` | Attribute Promote "first" | 3.5 vs 15.4 ms |
| `segment_reduce` sum / min / max | Attribute Promote | sum 21.9 vs 63.6 ms, min 106 vs 343 ms |
| `segment_reduce_into` | Attribute Promote on huge geometry (span after span, same bits) | folds into an existing output |
| `chunk_bounds` (4M points, 64K chunks) | `ChunkTable.update_bounds` from host data | 6.8 vs 30.4 ms |
| `morton_order` (4M points) | sorting particles so index chunks are compact in space | 344 vs 1147 ms |
| `morton_codes` (4M points) | LOD octree cells | 273 vs 672 ms |
| `lod_cluster` (4M points, one level) | LOD nodes: mean and bounding sphere per cell | 108 vs 383 ms |
| `pack_splats` / `unpack_splats` (1M splats) | compact splat records (`core/splatstore.py`) | 33 vs 223 ms / 11 vs 119 ms |
| `quantize_chunks` / `dequantize_chunks` (1M points) | 16-bit positions per chunk box | 3.9 vs 50 ms / 2.0 vs 28 ms |
| `concat_bytes` / `concat_offset_i64` (4 x 1M x 3 float64; used from 32 MB, below it numpy is as quick) | `Geometry.merge` | 6 vs 25 ms |
| `lod_select` (one camera, budget 200k; 10B-element tables) | `PointLOD.select`, `MeshLOD.select` | points (152,588 chunks) 6 vs 380 ms; meshes (610,352 chunks) 14 vs 3,020 ms |
| `mesh_levels` (2M triangles, one bucket) | `meshstream.bucket_levels` vertex clustering | 0.28 vs 2.7 s (whole bucket 1.2 vs 3.4 s) |
| `unique_pairs` (6M edges of a 2M-triangle mesh) | viewport wires (`geo_overlay.prim_edges`) | prim_edges 0.6 vs 4.7 s |
| `splat_levels` (1M splats, all levels) | `lod.splat_levels` (SplatLOD, `stream.build_splats`) | 0.17 vs 2.8 s |
| `brick_build` (hard object, 256 cells) | `BrickStore.from_field` / `from_distance` | 117 vs 643 ms |
| `brick_edges` (hard object, 256 cells) | `bricks.find_edges` (twin sampling through `sdf_eval`) | 406 vs 1281 ms |
| `tile_lsq` (1M samples, 30 CG steps) | `colour_quality.Tiles.fit` (`BrickStore.bake_tiles`) | 0.94 vs 4.0 s |
| `tile_raster` (1M grid points) | `colour_quality.raster` (the tile bake's even grid + texture read) | 99 vs 826 ms |
| `tile_fit_prep` (1M samples, 8x8 tiles) | `Tiles.fit` set-up: tile keys, texel averages, bilinear weights | 52 vs 184 ms |
| `tile_dilate` (16k 8x8 tiles, 85% empty) | `colour._dilate` (empty texels of fitted and coarser tiles) | 42 vs 665 ms |
| `bc7_encode` / `bc7_decode` (1M texels) | `blocks.bc7_*` (colour tiles) | 47 vs 1605 ms / 7.8 vs 93 ms |
| `bc4_encode` / `bc4_decode` (1M texels; BC5 is two) | `blocks.bc4_*`, `bc5_*` (roughness + metal, occlusion, normals) | 18 vs 313 ms / 0.6 vs 45 ms |
| `brick_rows` (1M finds, hard object, 256 cells) | `bricks.Level.find` (every brick lookup by coord) | 6.9 vs 87 ms |
| `BrickGen` (hard object, 256 cells: a generation + 16 sculpt dabs) | `gen.new_gen`, `BrickGen.edit` (brick objects, docs/BRICK_EDITS.md) | 18 vs 154 ms |
| `winding_inside` (500 points, 40k triangles) | `fracture.winding_inside` (fracture seeds); same answers off the surface | 66 vs 4762 ms |
| `voxel_fill` (40^3 cells, 40k triangles) | `tetmesh.voxelize` (solids for modal sound) | 5.8 vs 1894 ms |
| `quad_positions` (20k vertices, 10 sweeps) | `quadmesh.solve` (retopology's position field) | 49 vs 609 ms |
| `rock_waves` (1M points, 4 octaves) | `rocks.noise` (rocks and terrain cliffs) | 125 vs 1561 ms |
| `ground_heights` (1M points, 2048 and 1024 px levels) | `look.ground.layer_height` (texture depth in terrain and rocks); within rounding | 102 vs 1151 ms |
| `phasor_sums` (1M points) | `terrain.phasor` (ravines) | 114 vs 2269 ms |
| `feather_beside` (735k points, sheets of 17 stations) | `hair.feather_layers.beside` (feathers kept apart) | 52 vs 1232 ms |
| `cliff_cut` (200k points near a wall) | `terrain.cliffs.carve` (terrain cliffs); within rounding | 115 vs 402 ms |
| `triplanar_read` (1M texels, a 2048 px image on 3 axes) | `paint.fills._triplanar` (images and library materials on painted objects) | 97 vs 1687 ms |

Measured on a 4-core cloud machine, best of 5 runs. `python native/orrunfx-core/bench/kernels.py` prints
this table again, with a single-thread column and the machine and its load (its first run, Dec 13: `pack_splats`
35 ms, against the 33 ms above and 89 ms seen by a judge on a loaded machine). The promote numbers use a quad
mesh's vertex-to-point owners (sum) or shuffled owners (min).

## Frame cache (`.orc`)

Recording a sim used to keep every frame in RAM and write USD text only at the end, so a crash lost the
whole run and a long run could not fit in memory. `CacheRecorder(path)` now streams each cooked frame to a
frame cache file (`src/orrunfx/core/framecache.py`, Rust side `native/orrunfx-core/src/cache.rs`):

- **Append-only records with a CRC32 each**, and a commit record after every frame. Opening a file keeps
  everything up to the last good commit and cuts off the rest, so a kill, a power cut or a full disk loses at
  most the frame that was being written. `tests/core/test_framecache.py` cuts files at every byte and kills
  a recording process (SIGKILL); `tests/crash` kills a recording engine and recovers it.
- **Arrays in parts of 64K rows**, byte-shuffled and compressed with zstd level 1 in parallel (about 2x
  smaller for float positions). Native speed on 4M points: writes 1.4 GB/s, reads 2.2 GB/s. Reading one
  frame reads only that frame, so a recording never has to fit in RAM.
- **Same format from Python.** The numpy twin reads and writes the same files (zstd from the standard
  library on Python 3.14 and up; before that it writes raw parts and can't read zstd parts).
- **Where it goes:** `start_recording(path)`, or with autosave on, next to the autosave as `<name>.orc`.
  `Engine.recover` reattaches it, so `export_cache` works after a crash and recording continues.
- **Full disk:** recording stops with `recording_error` in the scene stats; the sim keeps running and every
  committed frame stays readable.

**Solver checkpoints** (`src/orrunfx/core/checkpoint.py`) go into the same file: while recording to a file,
the whole sim state is saved with a frame at most every `CHECKPOINT_SECONDS` (30 s). A checkpoint walks the
scheduler, coupler and every solver (and the Orrun FX, Newton and splatchar objects they hold) and keeps every
Warp array, numpy array and plain number by its attribute path, so solvers need no checkpoint code. Arrays
that did not change since the last checkpoint are not written again. `Engine.recover` builds the sim, cooks
one frame and writes the last checkpoint back: the run carries on **bit for bit** as if it never stopped
(tested on rigid bodies with sleeping islands, SPH, VBD cloth, metal sheets, gas with growing tiles, and
characters). A solver that keeps its state in another process (ZOZO) sets `checkpointable = False`; such a
sim records frames but restarts from frame 0 after a crash. An object can define `after_restore()` for state
it derives from its arrays.

## Baking in a separate process, and the memory guard

`Engine.bake(end, path, fresh, memory_limit_gb)` (also an MCP command) runs the simulation in its own
process (`core/simworker.py`; the installed app runs a copy of itself with `--simworker`). It streams every
frame and checkpoint to the crash-safe frame cache, so:

- **a solver crash** (a segfault, an access violation, a CUDA fault) ends only the bake. The app and the
  open scene stay up, the result says `crashed` with the log tail, and baking again carries on from the last
  checkpoint, bit for bit;
- **running out of memory** never happens silently. `core/memguard.py` checks once a frame for free RAM
  (keeps 1 GB or 5% free, or `ORRUNFX_RAM_RESERVE_GB`), the bake's own size (`memory_limit_gb`) and free GPU memory (keeps 512 MB). When
  one runs short, the bake writes a checkpoint and stops with the reason (`stopped`), so you can free memory
  and bake on;
- a changed scene bakes from the start, never on top of another scene's frames.

`export_cache` writes the baked frames, and `step` in the app carries on from the bake's last checkpoint.

## Playing a sim in a separate process

`core/livesim.py` runs an interactive sim in a child process (`python -m orrunfx.core.livesim`, the installed
app `--livesim`). `SimProcess(scene, cache=...)` builds it there and `step(n, on_frame)` returns one viewport
`Snapshot` (app/snapshot.py, plain numpy, no Qt) per frame, bit for bit the frames of the same run in the app's
own process. When a solver crashes the process, `step` raises `SimCrashed` with the last frame reached and the
app keeps running; `restart()` carries on from the frame cache's last checkpoint. The memory guard stops play
after a checkpoint (`stopped` says why). A frame's big arrays skip the pipe: they go through a ring of four
shared-memory slots (regrown when a frame outgrows them), and the worker never overwrites a slot the app has not
read. A 1M-point frame takes about 5 ms (19 ms as a pickle through the pipe). In the app, `SimWorker(engine,
sim_process=True)` (or `ORRUNFX_SIM_PROCESS=1`) plays through it: any scene edit starts a fresh process from
frame 0, and a crash emits `simCrashed(frame, resumed_from, log_path)` and carries on from the last checkpoint.
It is **on by default** (`ORRUNFX_SIM_PROCESS=0` plays in the app's process, as before). The app's engine then
never builds the sim: the UI asks `SimWorker.sim_frame` for the frame, and drag and pinch act at it through
`Engine.sim_elsewhere` (the play process runs the change again from the start). A crash shows a toast with the
frame and the log (one `sim-crash-*.log` per crash in the app's log folder) and drops the cooked frames past the
checkpoint play carries on from. A baked or recovered cache of the same scene is lent to the play process, so
play carries on from the bake's checkpoint, and handed back before `export_cache`, `bake` or recording.
Known gap: agent tools that step on their own (`contact_sheet`, `scene_image` of a running sim, gas exports,
`bake_hair_hull`) still build a sim in the app's process. `Engine.cancel_bake()` stops a running bake from any
thread; baking again carries on from its last checkpoint. After a crash of the whole app, recovering the scene
moves the bake cache to the new session (`recovery.adopt_cache`), so baking again carries on there too
(`tests/crash/test_kill_app_mid_bake.py`, on the CPU and on CUDA in `gpu-tests`; docs/handoff/KILL_TEST.md).

A frame carries at most `ORRUNFX_VIEW_POINTS` (2M) fluid particles to the viewport: past it every k-th particle
is gathered on the solver's device with its speed (`app/snapshot.fluid_view`), so a big fluid never copies all
positions and velocities to the host each frame. Solvers and caches keep every particle.

## Level of detail

`src/orrunfx/core/lod.py` builds LOD for point and splat sets (4M points in 1.8 s). Points are sorted in
Z-order and cut into chunks. Each coarser level groups the points of an octree cell, never across a chunk,
taking the next cell size that at least halves the nodes, until each chunk is one node. A node is its points'
mean, with the smallest sphere about it that holds every point's own sphere (radius = the node's error,
exact over the leaves).

`PointLOD.select(eye, fov_y, height_px, max_error_px, budget, visible)` gives each chunk the coarsest level
whose error, projected from the chunk's nearest point, stays under the pixel bound. Over budget, it raises
the bound (binary search) until it fits. `select_views` splits one budget over several views by weight
(hero ~70%), and `visible` comes from `ChunkTable.set_views`. `Selection.gather()` returns the points and
radii to draw. **Simulation never reads LOD**: solvers keep every point. LOD only picks what is drawn and
streamed, so culling never starves a sim.

`SplatLOD` adds what the renderer draws for a coarse node, weighted by opacity x footprint area: mean colour
(band 0 only), a moment-matched Gaussian (the children's covariances plus the spread of their centres, stored
as scale + wxyz rotation), opacity that keeps coverage, `1 - prod(1 - a_i A_i / A_node)`, and material and
shell by weighted majority. Hair fibres (surfel kind 3) get their own LOD and never merge with surface splats.
`quantize(selection)` packs positions per chunk as uint16 against the chunk's float32 box
(`q = round((p - lo) / max(hi - lo, 1e-9) * 65535)`, decoded `lo + q (hi - lo) / 65535`) and radii as uint16
of `r / max(hi - lo)`; `dequantize` is the reference decoder. 400k splats build in about 3 s.

### Streamed results (out of core)

`src/orrunfx/core/stream.py` builds the same `PointLOD` for a point set bigger than RAM, such as a node result
spilled to disk (docs/GRAPH_EVALUATOR.md "Bigger than RAM"), and keeps its levels on disk:

1. Bounds of the finite points, span by span on the row pool.
2. A histogram of the top 21 Morton bits (2^21 octree cells); runs of cells in Z-order become buckets of about
   8M points (`ORRUNFX_STREAM_BUCKET_ROWS`). A bucket is a compact region. A bucket over twice that (points
   crowded into one cell, e.g. a dense site far from a stray point) is grouped again inside its own bounds, up
   to 3 times (63 bits); identical points are cut by index.
3. A counting sort of the point indices by bucket (a spilled int64 array; indices rise inside a bucket, so the
   next step reads the source front to back).
4. One `PointLOD.build` per bucket, a few at once (`ORRUNFX_STREAM_WORKERS`, default up to 4, fewer when free
   RAM is short), appended in bucket order to raw files. Each bucket is padded to 22 levels by repeating its top
   level (one node per chunk), so every chunk has every level and the files stay in chunk order.

The result is an ordinary `PointLOD` whose levels are memory maps: `select` reads only the per-chunk tables
(`max_error`, `nodes`), and `Selection.gather` pages in only the chunks it draws. Peak RAM is a few buckets
whatever the point count; the per-chunk tables are 22 x 8 bytes x 2 per 65,536 points (10 billion points:
about 50 MB). A set that fits one bucket gives exactly `PointLOD.build`'s nodes (tests/core/test_stream.py).

**Folder format `orrunfx.stream/1`** (numpy alone can read it; `meta.json` is written last, so a folder without
it is an unfinished build): `meta.json` (`n`, `chunk`, `levels`, `chunks`, `level_nodes`, `bounds`), `order.npy`
(n int64: sorted row -> source row, for attributes), `lo.npy`/`hi.npy` (chunks x 3 float32 boxes),
`max_error.npy` (levels x chunks float64), `nodes.npy` (levels x chunks int64: nodes of each chunk per level;
their running sum is where a chunk starts in a level file), and per level `L{l}.P.f32` (nodes x 3 float32
little-endian), `L{l}.R.f32` (radius), and from level 1 `L{l}.count.i64` and `L{l}.first.i64` (the node's
first sorted leaf). `stream.open_lod(folder)` maps one; `stream.save(lod, folder)` copies one. Scratch builds
live in `<spill folder>/lod/lod-<pid>-...`, are removed when the LOD is freed, and folders of dead processes
(or older than a day) are swept at the next build.

**The viewport.** A displayed point cloud over 2M points is no longer drawn as its first 2M points:
`geo_overlay.build` starts `stream.view(P)` in the background (once per cooked array; copy-on-write means a
cooked array never changes; one build at a time, and builds of clouds no longer shown are cancelled). Both
viewports call `stream_overlay()` each paint for the display and template clouds: it picks at most 200,000
points or LOD nodes for the camera (nearest chunks finest), gathered on a worker thread while the last points
stay drawn, and repaints on a timer until they land. Frame All uses the exact box. If a build fails (full
disk), the cloud falls back to its first 2M points with a warning in the log. The camera's frustum leaves out
chunks it can't see (`lod.frustum_visible`), so the budget goes to what is in view.

**Attributes on nodes.** `stream.build(..., attrs={"Cd": colours})` (and `PointLOD.build(attrs=)`) carries
per-point rows to every level as the mean over each node's points, stored as `L{l}.<name>.f16` for colours
and directions (`Cd`, `Alpha`, `N`) and `.f32` for the rest (meta `attrs`: name -> width and dtype). `Selection.gather_attrs(names)` returns them for the gathered nodes (`count` = leaves under a
node). A streamed cloud with `Cd` is drawn in its colours (crosses grouped by rounded colour); so is a normal
cloud.

**Object clouds** (a 3-vector `scale`) over 200,000 objects stream too: radius |scale| (worked out in the
background build), `scale` as a float32 attribute, frustum test grown by the chunk's largest radius;
real boxes where a node is one object, a cube as big as the node's sphere for coarser nodes, at most 50,000
boxes per camera.

### Streamed meshes

`src/orrunfx/core/meshstream.py` does the same for a mesh over 2M points or 2M triangles (Field to Mesh of a
town, a big scan):

1. `Tris` numbers the fan triangles of the closed polygons (as `Geometry.triangles`) and makes any span of them
   on demand from the polygon arrays (a running sum per polygon, spilled when huge).
2. The triangles' centres go through `stream.group`: compact buckets of about 2M triangles.
3. Per bucket: triangles in Z-order of their centres, cut into chunks of 16,384 (finer than points, so a camera
   close to a big surface spends its budget near itself). Coarser levels are **vertex clustering** on the octree
   of the whole mesh's bounding cube: at depth d each corner moves to the mean of the bucket's corners in its
   cell, triangles whose corners share a cell vanish, repeats in a chunk go. A depth is kept as a level when it
   at least halves the triangles (about 4x per level on a surface), down to none. A chunk's error at a level is
   the farthest any of its corners moved (made non-decreasing over levels), so `PointLOD.select` works
   unchanged (budget in triangles). Level 0 is the triangles as they are.
4. Levels are appended to `L{l}.T.f32` (three float32 corners per triangle), padded to 22 levels by repeating a
   bucket's coarsest one. **Folder format `orrunfx.meshstream/1`**: `meta.json` last (`n` triangles, `chunk`,
   `levels`, `chunks`, `level_tris`, `bounds`), `order.npy` (level-0 triangle -> source triangle in `Tris`
   numbering, for per-face attributes later), `lo.npy`/`hi.npy`, `max_error.npy`, `nodes.npy` (triangles per
   level and chunk). `meshstream.open_mesh(folder)` maps one.

A cell split between two buckets has one corner position per bucket, so a seam can open by at most the error of
the levels on either side, which the selection keeps under a pixel. The viewport draws at most 1M triangles per
camera with flat normals worked out off the UI thread; Frame All uses the whole box; the software viewport draws
a sample of the triangles' wires. A failed build falls back to the old drawing (faces among the first 2M points).

### The LOD cache (kept across restarts)

A finished viewport build (points, objects or mesh) is moved, with one rename, into a folder named by the
content key of its source under the LOD cache folder (`ORRUNFX_LOD_CACHE_DIR`, default `lod` beside the disk
node cache folder; `ORRUNFX_LOD_CACHE=0` turns it off; `ORRUNFX_LOD_CACHE_GB`, default 20). The next session
opens it instead of building. The key is a blake2b of the source arrays hashed span by span on the row pool, or,
for an array memory-mapped from a disk node cache file, that file's name and offset (already a content key: no
hashing of gigabytes). Least recently used folders go when the cache is over budget (folders open in this
process stay); a folder that won't open is deleted and built again; unfinished builds (`tmp-<pid>-...`) of dead
processes are swept. If the cache folder can't be used (no room, read-only) or one build is bigger than the
whole budget, the build goes to the scratch folder as before. `node_cache_info` / `clear_node_cache` (MCP) report and clear it under `lod`.

Measured (4-CPU cloud container): mesh build of a 10M-triangle wavy grid 10.5 s (levels 10M, 2.8M, 745k,
188k, ...), select + gather of 1M triangles 7-14 ms; content key of 20M points + colour 0.16 s; a 20M-point cloud
with colour 9.6 s to build, 0.3 s to open from the LOD cache in a new session.

Measured (4-CPU cloud container, uniform points, spill forced): 20M points 6.9 s streamed vs 9.9 s for the in-RAM
`PointLOD.build`; 50M points 18.3 s with peak extra RAM 3.6 GB (four 8M buckets in flight) for a 1.2 GB
float64 source on disk; select + gather of a 200k-point view 4 ms.

### Streamed splats

`stream.build_splats(points, scale, rot, color, opacity, material, shell, kind)` builds `SplatLOD`'s levels out
of core, bucket by bucket as `stream.build` (buckets of 2M splats; any input may be a spilled map). Each bucket is a
`PointLOD` with radius 3 sigma plus `lod.splat_levels` (the same rules as `SplatLOD`, exact over each node's
leaves). The folder is an `orrunfx.stream/1` folder with meta `kind: "splats"` and, per level, beside `P`/`R`:
`L{l}.center.f32` (3, the opacity x area weighted centre the covariance is about; `P` is the plain mean that
`R` bounds), `L{l}.scale.f32` (3, sigma), `L{l}.rot.f32` (4, wxyz), `L{l}.opacity.f32`, `L{l}.Cd.f16` (weighted
albedo), `L{l}.material.i32`, `L{l}.shell.u8`; each is in meta `attrs` with its width and dtype. Hair splats
(kind 3) never merge with the surface: they are a second stream in `hair/` (root meta `hair: "hair"`); the root
`meta.json` is written last, so it commits both. With no surface splats the root has `n: 0` and empty files.
`stream.open_splats(folder)` maps one (`.surface`, `.hair`: PointLODs whose level `attrs` are those files;
`SplatStream.gather(selection)` gives `SplatLOD.gather`'s dict); `stream.make_splats(...)` goes through the LOD
cache. A set that fits one bucket gives `SplatLOD`'s nodes and attributes exactly (tests/core/test_splatstream.py).
Measured (4 CPUs, random splats): 10M splats 5.6-5.9 s with 1.7-2.1 GB peak extra RAM using the compiled
`splat_levels` (numpy twin: 21 s, 4.2 GB). RAM is constant in n: ~300 B per splat of a bucket (900 B with the
twin), four buckets in flight at most, fewer when RAM is short.

### Brick stores (the unified field, U1)

The unified material field's brick store (`orrunfx.unified.bricks`, [UNIFIED_FIELD.md](UNIFIED_FIELD.md) "U1:
the brick store") is a third `orrunfx.stream/1` folder kind: meta `kind: "bricks"` (with its own `version`),
`meta.json` written last, raw little-endian files numpy (and a GPU upload) maps as they are. Per level `l`:
`L{l}.coord.i32` (bricks x 3, sorted by Morton key), `L{l}.key.u64` (the keys, for a binary search),
`L{l}.sdf.u8` (bricks x 512: the distance at the 8^3 cell corners), and where the store has surface tiles
`L{l}.facing.u8` (a 6-bit facing mask), `L{l}.tile_first.u32` and one `L{l}.<channel>.<bc7|bc5|bc4>` file of GPU
blocks per tile channel; custom channels are `L{l}.<name>.<u8|u16|f16|f32>`. Sharp edges (level 0 only, and
only for the cells an edge or corner passes through): `L0.edge_cell.u32` (sorted cell ids, brick index * 512 +
z * 64 + y * 8 + x) and `L0.edge_planes.u8` (10 bytes a cell: a header byte with the plane count and max/min,
then 2 or 3 planes as an octahedral normal and an offset; UNIFIED_FIELD.md "Sharp edges"). Edit layers are brick stores in
`layers/NN-name/`, referenced stores in `refs/NN/`, instances in `instances.f32` (3x4 each) and
`instances.ref.u32`. It is not built from points, so it has no `order.npy` or chunk tables, and
`stream.open_lod` refuses it (no `level_nodes`); read it with `bricks.open_store`. Nothing in it is Rust yet: the
reference reader is numpy (2 to 3 us a distance read, 4 to 7 us a tile read on 4 CPUs), and a compiled or GPU
reader belongs with the views from bricks (U2, numpy on threads today: 2.4-2.7 us a splat, 2.1 us a particle,
whose level-0 reads are the first place a compiled reader would pay) and Orrun Render (U4), under the same 1.5x
gate as every kernel.

### Splat levels

`lod.splat_levels` runs in the compiled core (`splatlod.rs`) when every float input is float32 or float16 and the
albedo is (n, 3) (`lod.native_splat_levels`: what `SplatLOD` and the stream pass; other inputs take the numpy
twin, and the stream sizes its workers for the twin's RAM then). It reads the splats once, through the LOD
order, for the finest coarse level; each coarser level is a union of finer nodes (Morton prefixes), so its
weight, centre, albedo and covariance come from its children (parallel-axis rule: C = sum W_c (C_c + d_c
d_c^T) / W with d_c the child's centre minus the node's). A level that is not such a union reads the leaves.
Coverage opacity and the majority material/shell depend on the node's own area and weights, so they read three
slim per-leaf arrays (a x area, material, shell: 24 B a splat) once per level. Nodes run in parallel with the
GIL released; nothing is (n, 3, 3).

It is not bit for bit the twin: sums run in another order and the 3x3 eigen solve is Jacobi, not LAPACK. The
tolerance (tests/core/test_native_splatlod.py): centre and albedo within 1e-6 relative, opacity within 1e-6,
scales within 1e-5 of the node's largest, the Gaussian (R diag(s^2) R^T) within 1e-5 of the largest variance
(axes may differ in sign, or anywhere in a plane of equal scales: the same Gaussian), material and shell
exact (ties go to the smaller value in both); NaN opacity or shape stays NaN, as in the twin. On random sets the float32 outputs came out equal to the twin's
except the axes' last bits.

### Select at 10 billion

`lod_select` (Rust) picks the level per chunk with the same binary search over the error bound as the numpy
twin, but judges far chunks in blocks: a tree over chunk ranges (Morton order, so ranges are compact in space)
keeps, per block, the largest top-level error in pixels and the node count at the top level. A block whose worst
chunk already fits takes the top level everywhere in one step; that is exact, so the levels and bound are the
twin's bits. Each search step costs what is near the camera, not the scene; the halves of big subtrees run on
the thread pool, and the GIL is released.

## Chunks

`src/orrunfx/core/chunks.py` is the scale core's unit of work, memory and visibility. Per-element arrays are
cut into chunks of 65,536 elements (`CHUNK`), so no Warp array nears its 2^31 limit:

- **`ChunkTable`**: per chunk, on the device, vec3 bounds (a Warp kernel from device points, or the compiled
  `chunk_bounds` from host points), a state byte (`ASLEEP`, `AWAKE`, `DIRTY`, with a version counter bumped by
  `mark_dirty`) and a relevance byte (`DORMANT`, `INFLUENCING`, `IN_VIEW`) set from camera frustums plus an
  influence margin. Solvers launch over `awake_ids()`. Gas uses one 16^3 block per chunk (`from_bounds`).
- **`ChunkedArray` + `MemoryBudget`**: host data chunk by chunk under a RAM budget (default half the free
  RAM). Least recently used chunks go to a scratch spill file and come back when read; `pin` keeps the ones in
  view. A full disk keeps chunks in RAM and sets `warning`; nothing is lost.
- **`plan_memory`**: before a big job, says whether it fits in RAM, VRAM and free disk, with a plain reason when
  it doesn't (lower the detail, simulate a smaller region, free disk).
- **`native.morton_order`**: Z-order sort, so chunks of sorted particles are compact boxes (SPH collider
  BVH and view relevance per chunk).

The sparse-solver work (docs/SPARSE_SOLVERS.md) maps its sleep flags onto chunk state and its view-driven
activation onto chunk relevance.

## Compact splats

A splatchar `SplatSet` keeps each splat in float64: binding, rotation, scales, opacity, albedo, roughness,
specular and a normal, 184 bytes. Ten billion of those would be 1.8 TB. `core/splatstore.py` keeps world-space
splats in 32 bytes (float32 positions) or 26 bytes (16-bit positions in the chunk's box), 5.75x to 7x less:

| Field | Encoding | Bytes |
| --- | --- | ---: |
| position | float32, or uint16 steps of the chunk's box (`lod.quantize`'s encoding) | 12 / 6 |
| rotation | smallest three: 2-bit index of the largest component, 3 x 10 bits | 4 |
| scale | float16 of log(sigma); a zero (a surfel's normal axis) stays exactly 0 | 6 |
| albedo | float16, linear ACEScg | 6 |
| material | uint16 (`look/` index) | 2 |
| opacity | uint8 of 0..1 | 1 |
| flags | shell (bits 0-1), kind (bits 2-4) | 1 |

`SplatStore.pack(...)` sorts each block in Z-order (`morton_order`) into CHUNK-row chunks, the same chunks as
`lod.SplatLOD` level 0, so its 16-bit positions are bit for bit what `lod.quantize` gives the renderer. Hair
fibres (kind 3) are a block of their own, with the renderer's five hair parameters as float16 beside them.
Positions are never float16. `from_splatset(splats, rest, posed)` poses a SplatSet with splatchar's own `pose`
and packs the result; the SplatSet and its binding format are not changed. `store.lod()` builds a SplatLOD from
the packed splats. Sims never read the store.

The round-trip gate (`tests/core/test_splatstore.py`): rotation within 0.3 degrees (worst case about 0.28),
scale within 0.4 % for sigma from 0.12 um to 3 km (0.8 % below), albedo within 1 part in 2048, opacity within 1/510,
positions exact (float32) or within half a step of the chunk box (2.3 um for a 30 cm chunk, 15 um for a
2 m one; skin's mean free path is about 300 um). A plain splat image of the packed splats stays within 0.5 % of the original, and a SplatLOD
built from them keeps the same tree (float32 positions), coverage within 2 % and mean colour within 0.002.

The kernels round float16 by hand (to nearest, ties to even, straight from float64, like numpy's cast), and
decoding a log scale reads a table of exp for all 65536 half values that numpy builds, so the twins give the
same bits without comparing two `exp` implementations. Packing still takes a `log` on each side; the two can
differ in the last bit of a float64, which changes the float16 only when it lands within that bit of a halfway
point (about one scale in 2^40).

### Who reads the store

- **Character solver:** `CharacterSolver.splat_store(name)` packs the posed skin splats (float32 positions).
  The Z-order is found once, at the first pose, and kept: a skin hardly reorders as it moves, and sorting every
  frame would cost more than packing. Each block's `order` maps a stored splat back to its SplatSet row.
  `surfels(name)` (float arrays) stays for scripts and MCP.
- **Viewport:** `character_view.gather` hands the store on in `Snapshot.characters[name]["surfels"]`. The GL
  viewport uploads each block's 20-byte records and positions as they are, and the surfel shader decodes them:
  smallest-three rotation, float16 log scales and albedo (GL reads half floats), 16-bit positions through a
  buffer texture of chunk boxes. A splat is drawn as an ellipse on its two axes, one sigma across. The
  QPainter fallback decodes on the CPU (`character_view.surfel_arrays`). A live sim in another process sends
  the store over shared memory like any other array.
- **Frame cache:** `CacheRecorder.record` writes each character's store as `splats/<name>/<block>.<array>`
  (records as (n, 20) uint8). `cache.read_splats(path, frame, name)` reads one back as a SplatStore, without
  the character core.
- **Orrun Render:** `splatstore.save(store, path)` writes an uncompressed `.npz` (format `orrunfx.splats/1`,
  the same arrays). `orrunrender.splatfile.load_splats(path)` decodes it with numpy into Gaussians, so the
  renderer still imports nothing from Orrun FX; its test checks the decode against a file this package wrote.
  Reading the records straight inside the renderer's kernels is the renderer's own later step.

## Copy-on-write geometry

`Geometry.copy()` shares every array with the original. A node takes its own copy of an array only when it
reaches for it to change it (`attribs[cls][name]`, `attrib()`, `groups[cls][name]`). Reads (`read()`, `P`,
`values()`/`items()` of the attribute dicts) give read-only views of shared arrays, so a write through them
raises instead of changing a result the cook cache still holds. Topology arrays are shared read-only; nodes
replace them. The 20-node chain on 1M points went from 1.6 s to 0.47 s (9.25 s before phase 0).

## Phases

Each phase has to show its speed-up, measured, before the next one starts. The target is the "living town":
a whole town of models and live sims, with a character being rigged that interacts with it, up to about
10 billion splats or polygons, on one GPU first, without losing work to a crash.

| Phase | What | Gate |
| --- | --- | --- |
| 0 | Python fixes: numpy fast paths (Transform, `add_prims`, promote) | 20 nodes on 1M points: 9.25 s before, 1.5 s after. The CI version (250k points) went from 1.09 s to 0.41 s |
| 1 | This crate, its fallback, parity tests, and CI on Linux and Windows | each kernel at least 1.5x its numpy twin; same bits; wheel under 2 MB |
| 2 | Scale core: crash-safe frame cache (done above), solver checkpoints and resume, data in 64K-element chunks (no array near Warp's 2^31 limit), copy-on-write attribute columns, streaming disk to RAM to VRAM under a memory budget | kill anywhere loses at most one frame; cache write at least 1 GB/s; the 1M chain in 0.5 s or less (done: 0.47 s with copy-on-write geometry, below) |
| 3 | Level of detail (data side done: `core/lod.py`) and the viewport: chunk bounds and a cluster hierarchy, per-view LOD budgets, render culling that never touches sim data, then the wgpu/Vulkan viewport after a 4090 spike (ported pass by pass from `gl_film.py`, see the UI and renderer threads) | per-view frame time on the town scene; FLIP gate against the GL viewport |
| 4 | Solvers in their own processes with a memory budget guard, so one solver crash or out-of-memory never takes down the app. Done: `bake` in a worker process with the memory guard, and interactive play in its own process (`livesim`, not yet wired into the viewport) | kill a solver mid-step, the app and the scene survive (tests/crash/test_bake.py) |
| 5 | Big sims on one GPU: simulate coarse and carry fine detail (splats bound to coarse sim cells, moved only where seen), sleeping by activity not visibility, out-of-core chunks | town scene sims on one 4090 within its VRAM |
| 6 | CPU algorithms picked by profiling (field mesher, pattern triangulation, fracture preparation, splat sorting) and the gas host loop as Warp graphs | each at least 3x on its own benchmark |

North star: the core and the node-graph evaluator run headless with no Qt, as a small CLI and MCP engine
for pods, render farms and agents.

Not planned: a UI in Rust, rewriting Warp kernels, or porting the sims. The study found Python wasn't their
bottleneck.

## Brick core (unified field)

The unified field's brick build and reads (stack judge round 2026-12-15: the brick core moves to Rust, numpy
stays the twin). `bricks.rs`, `sdf.rs`, `mesh.rs`:

- `sdf_eval`: a field recipe compiled to a program (`orrunfx.unified.sdf_native.compile_model`: shapes,
  booleans with every blend, morph, groove, shell, offset, displace, mirror, array, radial, transforms, and in `warp.rs` every
  deform, curve sweep, weld bead, NURBS surface and plain band correction) and
  evaluated the way the recipe's numpy code is, batch for batch, including where it culls. Recipes with
  edge, damage or scatter nodes, a sculpt layer's band, a band of over 8192 tiles or an image over 512 x 512 give None
  and use the recipe. `tests/unified/test_native_warps.py` holds `warp.rs` within 1e-9 m of numpy (1e-7 for the
  iterated lattice and NURBS maps) (but where two bends of a curve deform are equally near, either answer
  is right). A million points: lattice, curve and noise deforms, sweeps, weld beads and NURBS surfaces 7 to 150 times
  as fast; bend, stretch, taper, twist and wave, cheap in numpy already, 2 to 3.5 times. Within rounding of the recipe (above).
- `SdfProgram`: a program kept parsed, `eval(points)`. `FieldModel.distance` reads fields with a deform, sweep, weld
  or NURBS surface through it from 512 points up, so picks and sculpting on them are as quick as the bake.
- `brick_build`: `BrickStore.from_distance` for a program (or a mesh): same bits as the numpy loop sampling
  the same program in the same batches. Also builds from an exact triangle-mesh distance (`meshsdf`: BVH,
  angle-weighted pseudonormal sign; same bits as the brute-force numpy twin). Without the core, meshes over
  `meshsdf.TWIN_MAX` triangles use Warp's BVH (`materials.exact_mesh_distance`).
- `brick_edges`: the sharp-edge pass (`find_edges`) for a program or mesh: same bits as the numpy code sampling
  the same program through `sdf_eval`. The numpy side keeps every sum in a fixed order for this (`_dot3`,
  `_seq_sum`, Cramer's rule in `_solve3` for the corner point), and the Rust side follows numpy's NaN and tie
  rules for max, min, argmax, argmin and median. The third pass (cells next to an edge cell borrowing its
  planes, `_borrow_planes`) runs in the same chunks and picks the same neighbour on ties.
- `brick_index`, `brick_find`, `brick_apron`: the runtime index every reader shares (docs/BRICK_LAYOUT.md)
  and the 9^3 apron built on it.
- `BrickGen` (a class, not a function): copy-on-write generations of a store's shape and the edit kernel on the
  bricks an edit reaches (docs/BRICK_EDITS.md). Its twin `unified.gen.BrickGen` gives the same pages, dirty
  lists, content hashes and undo byte counts; `gen.new_gen` picks one. The compiled edit finds the bricks in
  reach chunk by chunk, so a dab costs the bricks it touches (about 1-2 ms on the hard object at 512 and 1024
  cells), not the store.

- The tile bake around `tile_lsq` (phase 4): `tile_raster` walks each triangle's even grid and reads the
  texture there (Python still projects the triangles and gives each its grid box, so the set-up is the twin's
  own code), `tile_fit_prep` makes the fit's keys, start averages and bilinear weights, `tile_dilate` fills
  empty texels, and `bc7_*` / `bc4_*` are the block codecs. All give the twin's bits. For the encoders the
  numpy side sums over a block's texels and channels one element after another (`colour_quality._seq`,
  `_dot3`) instead of numpy's pairwise sums and einsum, whose order isn't fixed; the compiled side does the
  same float32 operations in that order. (Without the core the numpy BC7 encoder is about 2x slower than
  before for this.) `brick_rows` is `Level.find` (Morton key, then the first key at or after it); a level
  whose keys aren't sorted gets the twin's answer.

Measured on a 4-CPU cloud box (no GPU): the hard reference object at 512 builds in 0.48 s instead of 3.06 s
(303 to 143 MB over start); with sharp edges, 1.9 s instead of 12.6 s (417 MB peak RSS against 584 MB). The
SciFi helmet's bricks take 18 s instead of 505 s, and its whole import (`materials.import_parts`: bricks, tile
bakes, BC encoding) took 198 s and 5.9 GB peak instead of 815 s and 7.3 GB after phase 2, and 86 s after phase
4 (227 s on the same box before it). What is left there is the compiled `tile_lsq` (~20 s) and `brick_build`
(~15 s), the normal map's shading frames (`materials.facing_normals`, ~11 s, numpy) and the coarse tile levels'
scatter (`_tiles_from_finer`, a few seconds). The apron is 20x faster.
