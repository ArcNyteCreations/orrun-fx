# Orrun Render reads the unified field (U4): handoff (Dec 14)

Owner approved U1 and renderer work for the field on Dec 14 ("I'm sold"), and asked that the renderer be both a
real-time engine and a film-quality full render engine. Plan doc (owner's Claude doc):
https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7. The owner's renderer design page and the unified-field design doc
could not be read from project sessions; this plan is the field plan of record until they point here.

## Phases (one PR each, fresh thread per phase)
FR0 CPU reference + U0 test data (this PR) -> FR1 field primitive in the Warp tracer -> FR2 BC7 tile materials ->
FR3 U1 reader (waits on the U1 PR) -> FR4 brick-glued light caches, denoiser, motion vectors -> FR5 viewport straight
from bricks -> FR6 film mode on the field -> FR7 = R8 hero gate. FR1, FR2 need nothing from U1.

## Brick contract (agreed with "Unified field: build U1 brick store", branch claude/project-thread-k341gs)
- `orrunfx.stream/1` folder, meta kind `bricks`, raw little-endian files numpy can map; one store = one object.
- Per level l: `L{l}.coord.i32` (n,3) Morton-sorted, `L{l}.key.u64`, `L{l}.sdf.u8` (n,512) at cell corners, x
  fastest; +1 corner in the neighbour, absent neighbour -> trilinear read of level l+1 (recursively; top dense).
  d = (q/255*2-1)*band*cell_l, band = 4 cells, negative inside. Level l+1 (i,j,k) parents (2i..2i+1, ...).
- Tiles: `L{l}.facing.u8` (6-bit mask, order +x,-x,+y,-y,+z,-z), `L{l}.tile_first.u32`, tiles of a brick in facing
  order; tile = r x r texels, r per channel in meta (4, 8, 16), (r/4)^2 BC blocks row-major; channels colour (BC7),
  orm (BC7), normal (BC5, facing frame), user channels. In-plane axes x:(y,z), y:(x,z), z:(x,y), not mirrored; read
  bilinear clamped to [0.5, r-0.5]; missing facing -> nearest neighbour brick's tile of that facing.
- Instances `instances.f32` (m,12) 3x4 local-to-world + `instances.ref.u32` into meta.refs; multi-mesh props are
  several stores. `resolve()` writes a flattened store (no layers for the renderer). Per-brick motion: later.
- Morton offset: FR0 offsets coords by 2^20 before interleaving; check U1's choice at FR3.

## FR0 findings (geometry; machine-independent)
- Flat and curved surfaces: within the 8-bit quantisation (surface error <= 0.02-0.03 cell).
- Sharp edges (U0 hard): rounded by a fraction of a cell; 1.2% of probe rays graze an edge by < 0.25 cell and miss;
  hits near edges up to 0.33 cell off. FR1 should show whether this is visible vs the mesh view; options: finer
  bricks at edges, or sharp-feature data per brick (a U1 question).
- Trilinear gradient normals are faceted (smooth object p99 5.3 deg); central difference of the field at half a cell
  is 1.2 deg. FR1 chooses the default by FLIP.

## FR1 done (field in the Warp tracer)
- `orrunrender.field_gpu`: FieldTree rides inside SplatTree (`gbvh.fld`), so every `trace`/`transmittance`/
  `peel_splats` sees it with no signature change. Hit kind 3, prim = instance; `hit_mat()` gives its material.
  Instance TLAS -> per-store brick BVH (batches of 8, no nested BVH queries). Apron f16 in cells + 6 face-neighbour
  rows per brick (1482 B/brick on device).
- Normals: smooth (default) = central difference across brick faces, falling back (blended 6-12 deg) to the cell
  gradient at edges. Smooth object glossy FLIP 0.0078 vs cell 0.0132 vs mesh view 0.0121.
- **Sharp edges ARE visible** (hard object FLIP 0.029 vs mesh view 0.0008; 71% of it at edges): rounded edges
  catch light, bore rim jagged, faint stripes on faces at an angle to the grid. Needs edge data in the store (U1): built as level-0 edge cells with 2-3 planes (UNIFIED_FIELD.md "Sharp edges").
  Pictures: project files `orrun-fx/renderer/fr1/`.
- Cache (real-time) mode: field has no entries until FR4; `cache_update_kernel` traces on through field hits like a
  young entry. Emissive and subsurface field materials refused (FR6 for SSS).
- Still to measure on the 4090: field rays/s, and `wp.Volume` (NanoVDB 8^3 leaves) vs plain arrays.

## For FR2 (next thread)
- Tiles by brick and facing (BC7 colour/orm, BC5 normal) on the field hit: the hit already knows instance, brick row
  and in-brick position (`_instance` in field_gpu keeps `best_b`, `best_p`); add them to FieldHit.
- FR4 caches glue to brick facings: kind 3 in `cache_entry` returns -1 today.
- Don't retry list (ROADMAP_FULL 2.1) applies to FR4 caches.
