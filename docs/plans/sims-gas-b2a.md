# Plan: gas hash index (B2a of boxless sparse domains)

Status: building 2026-12-19. Brief: project files orrun-fx/sims/boxless/BRIEF.md ("Revision after Fable review").
P0 (sparse sealed pockets, PR 561) is merged.

## Goal

Kernels stop looking gas tiles up in a flat map over the box round all active tiles. The device index becomes
a hash of the active tiles (memory and upload in proportion to the tiles, not to their box) plus a cached
26-neighbour table per tile, so the common lookup stays one dependent read. Box semantics are kept: same
domain, same closed sides, same slots, same numbers.

## Scope

- `gas/tiles.py` (shared host code): open-addressing hash of tile coordinates (3 ints + slot per entry, load
  at most 1/2, linear probing, built in a fixed order so it is the same every run) and a 27-entry neighbour
  table per slot (self included, -1 where the neighbour is inactive or outside the domain), updated only for
  added and removed tiles and their neighbours. The box map (`_box`, `_box_lo`, `_update_box`) goes. Slots stay
  persistent with the lowest-free free list; new tiles take slots in domain (C) order as today.
- Simkit engine (`gas/vk.py`, `simkit/shaders/gas.slang`): `Grid` carries the hash and neighbour table instead
  of the map. `index()` keeps its signature, so the ~25 call sites stay as they are: a lookup within one tile
  of the thread's own tile (set by `voxel_of`) reads the neighbour table; anything further (back-traces of fast
  smoke, kernels without a home voxel, other grids) probes the hash. Device buffers persist; after a tile
  change only the changed hash entries, neighbour rows and slot coordinates are written (a scatter kernel),
  not the whole index (the "partial map upload" P0 deferred).
- Cross-level lookups of the multigrid (`pg_coarsen_kind`, `pg_restrict`, `pg_prolong_add`): a parent slot per
  fine slot and 8 child slots per coarse slot, so they read a table instead of probing.
- Coarse levels persist and follow the fine tiles with `set_tiles` instead of being rebuilt on every change.
- Warp twin (`gas/grid.py`, and through it `pressure.py`, `ops.py`, `coupling.py`, hair and cloth samplers):
  `GridView` carries the same hash; `index()` probes it (the twin is the CPU reference; no neighbour cache).
- Docs: docs/SPARSE_SOLVERS.md "Gas tile index", docs/PYRO.md if it names the map.

## Out of scope

- Removing the box, open halo, culling, Gas Domain v4, per-component solves (B2b).
- MPM (B1), the shared simkit block-hash module (extracted later from B2a/B1), liquid.
- 64-bit block keys / positions past the domain (B2b: the hash already takes signed int3 keys).
- Any change of numbers, scene format or node behaviour.

## Acceptance

1. Bit-identical: `python -m orrunfx.gas.index_gate` (field hashes of every grid field, every coarse level's
   fields, active tiles and pressure iterations per step) agrees with main on the same machine for both the
   Warp CPU twin and the simkit engine on lavapipe. Scenes: MacCormack and conservative smoke, fire with
   turbulence and a box source, closed walls, cross wind, fast wind (back-traces leave the home tile by about
   4 tiles), two plumes 6 m apart, a rigid crate rasterized into and dragged by the gas. Same on the 4090
   (one pinned run, `target=obelisk gpu=4090` or `target=moonhome`).
2. Lookup test (CI, lavapipe + Warp CPU): kernel `index()` equals the host lookup for every voxel offset up to
   2 tiles from each active voxel's own tile, on grids with tiles far apart and at domain edges; cross-level
   tables equal the hash lookups.
3. Existing gas tests pass (tests/gas, tests/hair and cloth samplers that read the gas).
4. Index memory and upload scale with active tiles: two fires 1 km apart on a diagonal index in < 1 MB on the
   device (box map: ~100 MB), measured in a test.
5. Speed: lavapipe step time within 10 % of main on the smoke column; 4090 gas step time within 10 % of main
   (same run as 1). Result in docs/SPARSE_SOLVERS.md.
6. Fresh-subagent verify against this file, reported in the PR.
