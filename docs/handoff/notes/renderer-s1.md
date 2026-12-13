# Orrun Render S1 handoff: streamed splat sets (Dec 13)

PR 283 (branch claude/project-thread-mxkkp5, auto-merge squash, label renderer-bench).

## State
- `orrunrender.streamed`: StreamedSplats(folder) reads orrunfx.stream/1 via memmaps; select(camera, max_error_px,
  budget, offscreen=8) (frustum by chunk sphere, off-screen chunks kept at 8x error, budget binary search, warns +
  over_budget when even top levels exceed it); gather -> Gaussians; ChunkCache LRU keyed by (folder, meta mtime).
- Splat streams: meta kind "splats" with per-level attrs center/scale/rot/opacity/Cd/material(i32)/shell(u8), agreed
  with compiled core; their stream.build_splats is a NEW compiled-core phase (not PR 281). Until then plain point
  streams render as isotropic sigma=R/3 nodes.
- Fixture tests/data/stream_v1.zip from make_stream_v1.py (needs orrunfx with PR 281's attrs; one-bucket stream ==
  SplatLOD tree, asserted).

## Numbers
- Coarse-node seam leak: moment-matched Gaussians with peak alpha 1 leak light at seams (+2.2% @2px, +7.9% @4px).
  Widen sqrt2 in-plane (flat) / sqrt2.5 (round): +0.2% @2px, -0.7..+2.1% @4px, +2..4% @8px.
- 4-CPU container, 1080p, budget 8M: 30M pts RSS 2.86 GB, 120M pts 2.93 GB; select 1-2 ms; gather 0.8-1.3 s.
- Error metric is the node radius R (3 sigma incl. splat size), so level 0 near the camera is already >1 px on big
  splats: budgets bind early (err 21-26 px on the 2 km terrain test).

## Open / next (S2, fresh thread)
- Per-chunk BVH under a top-level wp.Bvh over chunk boxes (wp.bvh_query_ray takes uint64 ids: keep an array of
  chunk BVH ids; two-level traversal in trace/peel_splats/transmittance/sss_walk). Avoids full rebuild per frame
  and the 2^31 cap. Touches render.py: coordinate with the young-cache and materials threads first.
- Compact 20-byte records read in kernels (~6x less VRAM per splat than today's ~150 B float arrays).
- Better than widening: let the compiled core write coverage-correct coarse nodes (or a flatter falloff for coarse
  nodes in the hit test). Select is O(chunks): ~150 ms at 10B; make it incremental for real time.
- Gather builds float64 Gaussians (host cost ~1 s for 8M); a float32 direct upload path would cut it.
