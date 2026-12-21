# Rust audit: what would be faster or simpler in Rust (2026-12-21)

Research only, nothing built. Method: two read-only Sonnet code sweeps (modeling/geometry, app/core) plus a
short numpy micro-benchmark on a 4-core Linux box. **Sweep speedups and day counts are estimates, not
profiles.** Measured numbers are marked (m). Start point: docs/audit/NATIVE_AUDIT.md (Dec 18) and
native/orrunfx-core (11.5k lines Rust, 39 kernels in `native.TWINS`).

## 1. Straight answers
- **Why did past answers say "no"?** I could not find the old answers, so this is inference. The question each
  time was whole-app or stack-level (Rust instead of Python+Qt, Mojo, rewrite the sims). That answer is still
  no: the heavy work is already Slang on the GPU, scipy/BLAS or the Rust core, and Qt paint is Qt. The Dec 12
  compiled-core study and the Dec 15 stack round already said Rust wins on CPU geometry (2-8x over good numpy)
  and moved the brick core. What had not been done is a per-module sweep for Python that is still on the CPU.
  NATIVE_AUDIT (Dec 18) was the first, scoped to numpy loops. Today's sweep adds the modeling, retopo, terrain
  and app/viewport sides, and (new, per Arc) the cost of having several code paths.
- **5x across the whole app?** No. **5-50x on specific CPU paths?** Yes, listed below.
- Correction to the sweeps: `np.add.at` is only ~4.5x slower than `bincount` on current numpy (m: 0.41 s vs
  0.09 s, 3M x3), not 10-50x. Still worth replacing, not a headline.

## 2. Where having several code paths hurts (the bigger finding)
| # | Duplication | Evidence | Cost | Direction |
|---|---|---|---|---|
| D1 | **A numpy twin for every Rust kernel** (39 in TWINS, same-bits rule) | tests/core/test_native*.py ~1000 lines; CI runs twins on main jobs and the wheel on "Compiled core" jobs; 119 commits touched core/native in 6 days; numpy twins were rewritten to sum in Rust's fixed order (`_dot3`, `_seq_sum`) so they are slower and odder than plain numpy; the silent-fallback bug (head import 10-20 min) existed only because a fallback exists | Every kernel is written, reviewed and kept in sync twice; CI time doubles; a missing wheel degrades silently | Make Rust the only path for kernels that exist for speed. Precedent already in repo: sculpt is `COMPILED_ONLY`. Needs abi3 wheels shipped for every platform (B50) and the installer to bundle it. Keep a twin only where a tiny reference oracle is useful in tests (test-only, not shipped). 2-3 agent days to delete twins and rewire tests; saves ~1 kLOC Python + CI minutes, and removes the `distance_np` brute-force trap |
| D2 | **Brick lookup/layout written in 4-5 places**: Rust `bricks.rs`, Python `unified/layout.py`, Slang `brick_read.slang`, simkit `bricks.slang`, `app/vk/shaders/field_view.slang`, plus `layout_check.slang` as a drift guard | docs/BRICK_LAYOUT.md golden vectors | Layout change = 4-5 edits; drift risk guarded by tests | Rust owns the layout. The Python copy goes (D1). GPU copies can't be Rust, but generate them from one spec (constants + one `ix_find`) so there is a single hand-written GPU copy |
| D3 | **Field programs evaluated three ways**: Python recipe (reference), `sdf.rs`, Slang `field.slang`; the Python one is only CLOSE to Rust (BLAS/einsum order) | `sdf_native.py`, native.py tier note | Three evaluators, one of them not bit-equal | The JSON program is the source of truth; Python only builds programs. Rust/Slang evaluate. Retire the Python evaluator after the GPU path covers it. 3-4 days |
| D4 | **Mesh welding / edge tables re-implemented 6+ times** with `np.unique(axis=0)` + `np.add.at` | meshsdf.weld, scan_skin.loop_subdivide/_weld/_hood, skin_surface._edges, texture_export.export_mesh, quadmesh._neighbours, bricks.py:420/1127/1804 | Each is slow (m: weld 1M pts 1.08 s) and each has its own bugs | One Rust mesh-topology kernel (weld, edge table, vertex scatter, 3-column unique). Replaces all of them. 4-5 days, the best value per day in this audit |
| D5 | **Two GPU stacks**: 63 files still `import warp` (hair, solvers, audio, gas, cloth_nedo/vbd) while sims move to Slang | grep | Two toolchains, two sets of kernels, CUDA-only parts | Not a Rust job; the Slang move is already planned. Don't port Warp code to Rust. |
| D6 | **Two viewports**: QPainter software viewport (`app/viewport.py` 1.9k lines, per-segment Qt objects) and Vulkan (`app/vk/`) | lavapipe is already the agreed software fallback | Every viewport feature written twice | Delete the QPainter draw loop once lavapipe fallback passes. Also removes the biggest per-frame Python cost (m: 400k line objects = 0.68 s per paint). Not Rust. |
| D7 | **Two mesh-query paths**: scipy KDTree in Python vs Rust `MeshBvh` | posing.penetration, meshquery._Twin | Two answers to "closest point" | Route through MeshBvh once D1 lands |
Where duplication is *fine*: GPU kernels vs CPU code (unavoidable), Warp-vs-Slang during the move (temporary).

## 3. Ranked ports (CPU hot paths; estimates unless marked (m))
| Rank | Port | Today | Expected | Effort |
|---|---|---|---|---|
| 1 | Mesh topology kernel (D4: weld, pseudonormals, tangents, loop-subdivide, edge tables, 3-col unique) | weld 1M pts 1.08 s (m); scan import path, once per import | 8-20x | 4-5 d |
| 2 | Quad retopo on Python lists/dicts (`quadmesh._Faces/_neighbours/_drop_folds/_merge`) | interactive per click, minutes at 1M faces | 20-50x | 6-8 d (half-edge structure in Rust) |
| 3 | Sculpt `_expand` Dijkstra graph via Python dict | 0.59 s per 3 of 26 offsets at 200k voxels (m) -> ~5 s at 200k, ~100 s at the 4M cap (extrapolated) | 50-200x; a numpy sort/searchsorted rewrite gets most of it | 0.5 d numpy, 1-2 d Rust |
| 4 | Viewport pick (`edit_mode.feature_at`, per-hover Python loop over 1k-50k features) | hover lag | 20-50x | 2-3 d (flat kernel) |
| 5 | SPH splat `fields/fuse.py` (`np.add.at` per offset) | once per freeze-liquid | 20-40x | 1.5 d |
| 6 | Terrain noise + erosion level loops | 16M+ point rasters | 8-15x (noise), 20-50x (level loops) | 3 d + 4 d; bit-exactness risk |
| 7 | Brick rebake dilate / 3-col unique (`character/stores.py:848`, `bricks.py`) | per pose edit | ~10x | 1.5 d |
| 8 | Node cache-key + plan builder (`nodegraph._Run.key`: json+sha1 recursion per evaluate) | matters above ~5k nodes | 10-30x on that phase | 3-4 d, must match existing keys |
| 9 | Laplacian smooth / normals with `np.add.at` (5 sites) | per smooth iteration | 4-30x; wire existing `segment_reduce` | 0.5-1 d |
| 10 | Redistance (`fields/filters.py`) exact EDT | 10-100M cells | 3-6x | 3 d |
Total for ranks 1-5 + 7 + 9: ~20 agent days. Python-only fixes (no Rust): batch Qt draws with numpy buffers,
retained draw list in `vk/viewport.py`, fewer deepcopies in `nodegraph`, `json.loads(json.dumps())` copies, blake3.

## 4. Where Rust would NOT help
GPU-bound Slang work (render, cloth, MPM, FLIP, gas); scipy compiled code (dijkstra, splu, KDTree builds,
connected_components); batched LAPACK 3x3 solves; ndimage filters; Qt widgets and the node editor's
per-item cost (Qt, not Python); JSON+zlib snapshots (C encoder); sha1/sha256; MCP/agent per-call overhead
(<5 ms vs seconds of work); sim host loops between GPU dispatches (<1.1x); anything already in TWINS.
Not read closely: audio, destruction, cloth_* CPU glue, most of simkit.

## 5. Redesigns Rust enables, honestly
- **Rust mesh-topology core (D4)**: yes. Replaces six copies and gives threads without the GIL.
- **Drop the twins, Rust-only kernels (D1)**: yes, and it is the biggest simplification. Risk: wheel must ship
  everywhere; source installs need a Rust toolchain or a wheel.
- **GIL-free threading**: kernels already release the GIL. The remaining serial part is Python glue in
  non-`parallel_safe` nodes: fix with a purity audit (1-3 d), or watch Python 3.13 free-threaded builds.
- **Zero-copy buffers**: livesim is already a shared-memory ring; mapping the slot into the Vulkan staging
  buffer saves one copy (1.3-2x on frame hand-off, 1-2 d). Python/Slang change, not Rust.
- **Rust node-graph store/evaluator**: only if graphs exceed ~50k nodes (3-4 weeks). Not now.
- **Rust app core / UI**: no. Qt stays; no gain.

## 6. Proposed order
1. D1 decision (owner call: Rust-only kernels?). 2. Mesh topology kernel (D4+rank 1). 3. Sculpt expand fix.
4. Retopo half-edge port. 5. Pick kernel + delete QPainter viewport after lavapipe gate. Then ranks 5-10 as
profiles justify. Re-profile on a real scene before each port (the real head and helmet imports).

## 7. Addendum: audio, destruction, cloth, simkit (added after Arc asked why they were skipped)
Coverage, stated plainly: a third Sonnet sweep read the **hot regions** (grep for loops, `np.add.at`,
`np.unique(axis=0)`, sparse assembly, then read around the hits), not whole files: audio/modal/{fem,synth,tetmesh,
shell,crumple,room,bubbles,render,bridge}, audio/events, audio/assembly/mix, audio/acoustics/bake,
destruction/{fracture,crumple,debris}, solvers/cloth_{vbd,zozo,unified}, cloth/{fit,hero}. I then checked by hand
the files it only grepped: cloth/{stitching,hardware,autosew,pattern,outfit,layers,edit}, destruction/{glue,joints,build},
solvers/{cloth_nedo,cloth_groups}, simkit/*.py, audio/{voice,foley}. Their loops run over panels, seams or tens to
hundreds of points (stitching.py, autosew.py, pattern.py), or are dispatch code (simkit); no port case. One more weld
copy: `cloth/hardware.py:233`. Not read: Newton/ZOZO/Slang internals (third-party or GPU). All times are estimates
from reading, none profiled. I did verify `cloth_vbd._add_sheet` by eye (per-edge Python loop plus per-particle
`wp.vec3` assignment).
Nothing in audio, destruction, cloth or simkit calls `core.native`; `native.unique_pairs` has one caller in the tree.

| Rank | Where | Problem | Expected | Effort |
|---|---|---|---|---|
| A1 | `audio/modal/tetmesh.py:~120 voxelize` | Python double loop over (y,z) rays x all triangles; 128^3 grid, 200k-1M tris; once per object bake | 100-500x (2D triangle grid, rayon) | 1.5 d |
| A2 | `solvers/cloth_vbd.py:~480-497 _add_sheet` | per-edge Python with tiny numpy calls, per-particle `wp.vec3`; 100k-1M verts; every garment re-sim; est. 30-60 s at 500k | 50-100x, mostly by vectorising | 0.5 d numpy, 1 d Rust |
| A3 | `solvers/cloth_zozo.py:~662 _locate` | per-vertex Python `np.allclose`; est. 30-60 s at 1M | ~100x | 0.5 d |
| A4 | `destruction/fracture.py:129 winding_inside` | brute-force winding number, points x all triangles; per fracture | 10-20x, 100x+ with BVH | 2 d |
| A5 | `destruction/fracture.py _subdivide/_rough` | per-face Python split loop, up to 8 rounds with full copies | 20-40x | 1.5 d |
| A6 | `audio/events.py:467-520` | Python loop over contact rows (1M+ for a rubble pile) | ~30x | 1 d numpy, 1.5 d Rust |
| A7 | `cloth/fit.py sections` | per z-slice Python loop, 100-200 slices on a 100k-1M tri body | ~30x | 1.5 d |
| A8 | `audio/modal/bridge.py:559, candidates():380` | per frame x object KD-tree + Python closest_on_triangle (1k-10k frames x 50-500 objects) | 20-50x with BVH | 3-4 d, needs golden tests |
| A9 | `audio/modal/{fem,tetmesh,shell}` `np.unique(axis=0)` edge/face dedup | 6M edge rows per 1M tets; `unique_pairs` already exists | 5-10x | 0.3 d (edges) |
| A10 | `solvers/cloth_unified.py:364,410,505` `np.add.at` per substep | minutes over a long sim | 10-30x via `bincount`/`segment_reduce_into` | 0.3 d |
| A11 | `destruction/crumple.py:~470` and `audio/modal/crumple.py:70` edge/hinge tables | per-triangle Python dict loop, same algorithm twice | 30-50x | 0.5 d |
Several of these are "vectorise in numpy first" (A2, A3, A6, A10, A11): about a third of the Rust effort for most of the gain.
Where Rust would NOT help: Warp modal ring/bubble/click synthesis and `_collide` kernels (GPU), `eigsh` shift-invert
(ARPACK dominates the bake), fftconvolve/resample_poly/sosfiltfilt, Steam Audio ctypes loops, ConvexHull/cKDTree,
manifold3d booleans, simkit dispatch code.

### More duplicated code paths found here (extends section 2)
- **`vertex_normals` written 10 times** with `np.add.at` (cloth/hero.py:51, audio/modal/{shell:73,tetmesh:47},
  cloth_unified:505, hair/field.py:35, core/character_view.py:38, character/{posing:318,scan_skin:335,skin_surface:225,grown_hand:161}).
  One Rust kernel (or the existing `segment_reduce`) replaces all ten. ~1.5 d including callers.
- **Edge/hinge adjacency written 5 times** (audio/modal/crumple, destruction/crumple, cloth_vbd `tri_of`, cloth/hero.py:82,
  cloth/fit `keys`). Folds into the topology kernel (D4).
- **Four cloth backends repeat sheet prep** (mass, radius, bend, seams, attachments: cloth_vbd:459, cloth_unified:237,
  cloth_zozo:828, plus NeDO) and `cloth_groups.py` has an explicit fallback between them. A bug fixed in one stays live
  in the others. Shared prep layer: 4-6 d, high regression risk; do it when the lineup shrinks (ZOZO is reference only).
- **Two sound-event extractors** (`audio/events.py` from physics records, `audio/modal/bridge.py` from baked frames)
  with separately duplicated slide/roll/impact thresholds; they will drift. Merge into one.
- Weld/dedup copy count is now 7 with `cloth/hardware.py:233`.
