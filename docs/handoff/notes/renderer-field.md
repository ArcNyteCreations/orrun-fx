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

## For FR1 (next thread)
- Warp kernel version of `field.intersect` as a third primitive in `trace`/`transmittance` (render.py), reuse the S2
  two-level BVH walk (`chunks_after`) for bricks under instances; upload the 9^3 apron as u8 or f16.
- Test: Warp result == `field.intersect` on `bricks_u0.npz` (CPU device), FLIP vs a mesh render of the same field,
  furnace on a field sphere. Also measure `wp.Volume` (NanoVDB, 8^3 leaves) on the 4090 against plain arrays.
- Don't retry list (ROADMAP_FULL 2.1) applies to FR4 caches.
