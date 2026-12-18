# Audit: numpy loops with no compiled version (2026-12-18)

Why: the real-head scan import ran 10-20 minutes on numpy twins because CI never built the core
(docs/plans/native-core-in-ci.md). That is fixed in CI. This list is what stays slow **even with the core**.
No porting happens in the thread that wrote it. Sizes marked unknown were not measured; measure before porting.
Tags: **port** = heavy, worth a Rust (or Slang) kernel; **fine** = small N, one-off, fallback or tool path;
**reference copy only** = numpy twin or oracle of a kernel that exists (slow only without the wheel).
Found by a read-only code sweep, spot-checked by hand (meshsdf.weld, pseudonormals, hair `_thin_evenly`, part_store);
rerun the sweep after big merges. Kernels that exist: see `native.TWINS` in `src/orrunfx/core/native.py`.

## Port candidates (no native version today)
| Where | What loops | Why it matters |
|---|---|---|
| `unified/meshsdf.py:28` `weld` | `np.unique(axis=0)` row sort over every vertex; run per part and again in `distance()` (l.142) | on the scan path of every mesh import (`part_store`, `import_nodes`, `materials`) |
| `unified/meshsdf.py:58` `pseudonormals` | `np.unique` on 3T edge keys, two `np.add.at` | same path; `segment_reduce` exists but is not wired here |
| `unified/materials.py:471` `_vertex_tangents` | three `np.add.at` per triangle set | same; rewire to `segment_reduce` |
| `unified/bricks.py:589` `BrickStore._pairs` | one scipy KDTree over all points, `sparse_distance_matrix`, query per point | single-threaded; pairs grow with instance radius |
| `unified/bricks.py:854` `_tiles_from_finer` | `np.unique` plus two `np.add.at` inside a 2x2 loop (8 calls) per finer texel | tile bake path (`bake_tiles`, `put_texels`, `resolve`); `tile_*` kernels cover its neighbours, not this |
| `unified/gen.py:228` `BrickGen.from_arrays` | Python loop per brick with sharp-edge records | store-to-generation path; `gen.rs` has no `from_arrays` |
| `core/lod.py:60` `PointLOD.build` | full `np.diff` over all N codes per level step | level selection is not native (`lod_cluster`, `chunk_bounds` are) |
| `hair/grow.py:46` `_thin_evenly` | Python heap over every root plus inner loop over neighbours | pure interpreter loop; root count unknown |
| `hair/scales.py:72` `layer_scales` | loops per root pair and per plate; 12-step bisection per plate | numpy scalar calls inside loops |
| `hair/field.py:125` `_closest_on_polylines` | every point against every segment (chunked einsum) | O(points x segments); the file already uses a KD-tree elsewhere |
| `unified/colour_quality.py:451` `kmeans` | `np.add.at` per iteration over all samples | callers `palette`, `patch_atlas`; production use not verified |
| `unified/texture_export.py:75` `export_mesh` | `np.unique(axis=0)`, three `np.add.at` per corner | export only |
| `hair/usd.py:77` `_ribbon_points`, `_ribbon_faces` | Python loop per strand | export only |
| `hair/scales.py:242` `plates_cross` | per plate pair per triangle | no caller under `src/` found (unused or tests only): check before porting |

## Risk to fix first (not a port)
`unified/meshsdf.py:114` `distance_np` is the brute-force twin (points x triangles). `part_store`'s native
`brick_build` branch (`materials.py:542-566`) calls `meshsdf.distance` with no size gate when `edges` is set, so a wheel that has
`brick_build` but lacks `sdf_eval` runs the brute force on any mesh size (edge cells only). CI now builds the full wheel, so this
only bites a stale local wheel; a gate (or an error under `ORRUNFX_REQUIRE_NATIVE=1`) would make it loud.

## Fine (leave)
| Where | Why |
|---|---|
| `unified/materials.py:430` `mesh_distance` (up to 30M samples, KD-tree chunks) | fallback only, when the welded mesh has no triangles |
| `core/import_nodes.py:339` `store_instances` | Python overhead per instance, small matmul each |
| `core/import_nodes.py:84` `_hash` | single-core C sha256, once per import |
| `unified/genstore.py:115` `load` | I/O plus sha256 verify per chunk |
| `character/stores.py:482` `hand_extra` | iterations scale with vein segments (few) |
| `unified/colour.py:350` `FlatColour`, `:469` `_dilate_flat` | colour measure/bench path as far as checked (port `_dilate_flat` if it proves to be on the bake path) |
| `hair/grow.py:160` `grow_paths`, `:346` `_ribbon_normals` | loops over steps or path points, vectorised over roots |
| `hair/solver.py:98` Warp kernels | GPU code, not CPU Python |

## Reference copies only (a kernel exists; slow only without the wheel)
`meshsdf.distance_np` (see risk above), `meshquery._Twin` (MeshBvh), `bricks.from_distance` (`brick_build`),
`bricks.find_edges` (`brick_edges`), `gen.BrickGen.edges` and `.edit` (`gen.rs`), `blocks.bc7_encode` (`bc.rs`),
`framecache._scan` (`cache.rs`).

## Follow-ups (not done here)
1. Port the first six rows (the scan and bake path) and measure on the real head; likely the next 2x after the core is built.
2. Gate or error on the `distance_np` case above.
3. A CI check that lists, per run, which `native.wants` calls fell back (a counter printed at exit when `ORRUNFX_REQUIRE_NATIVE=1`).
