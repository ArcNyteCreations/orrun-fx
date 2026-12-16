# Orrun Render reads the unified field (U4): handoff (Dec 14)

Owner approved U1 and renderer work for the field on Dec 14 ("I'm sold"), and asked that the renderer be both a
real-time engine and a film-quality full render engine. Plan doc (owner's Claude doc):
https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7. The owner's renderer design page and the unified-field design doc
could not be read from project sessions; this plan is the field plan of record until they point here.

## Phases (one PR each, fresh thread per phase)
FR0 CPU reference + U0 test data (this PR) -> FR1 field primitive in the Warp tracer -> FR2 BC7 tile materials ->
FR3 U1 reader (waits on the U1 PR) -> FR4 brick-glued light caches, denoiser, motion vectors -> FR5 viewport straight
from bricks -> FR6 film mode on the field -> FR7 = R8 hero gate. Splats are import/export only (owner, Dec 14): FR5 has no
splat fallback for weak GPUs. FR1, FR2 need nothing from U1.

Owner bar for humans (Dec 14): a macro shot of a finger must look photoreal, close enough to see vellus hair. Plan
doc section "Photoreal humans in extreme close-up" places the work:
- FR4: the N3b skin exit-light cache on brick facings; the FR2 judges' real-time firefly clamp (viewport and
  denoiser input only) and a filmic display transform instead of clipping (EXR stays scene-linear).
- FR6: the six SkinParams (melanin, eumelanin, blood, oxygenation, epidermis_mm, scatter) as 16-bit surface channels
  in bricks (not 8-bit BC tiles; dermal blood is about 0.002), a bake and a renderer read. Fine relief (ridges ~0.45
  mm apart, 0.05-0.1 mm deep; pores; wrinkles) from low-rate detail recipe channels as a displacement at hit time
  (per-brick amplitude/slope bound, bracketed root find, analytic gradient, d - h(p) for SSS inside tests); skin at
  0.5-1 mm cells. Baked ~0.05 mm regions only for freeze/export and as the reference; the gate is judged both ways.
  Exemplar data before U5 codes if the recipe looks procedural. Lifts `Scene.add_field`'s subsurface refusal.
- FR8: strand hair primitive (curve BVH, Huang BSDF), vellus hair; the splat-hair path is dropped.
- Character judges (Dec 14, owner asleep; SUMMARY in project files orrun-fx/judges/2026-12-14/characters-bricks/):
  FR6 gets C2 tricubic distance + analytic normals on ~0.25 mm hero stores, an analytic sub-cell epidermis over the
  random-walk dermis (FR6 before the character recipe is judged), sebum/sweat film, two-lobe specular, roughness from
  relief with variance-preserving filtering, displaced shadow rays, hero/body instance priority with a blended seam
  (format with the unified track). FR8: thin-fibre BSDF with analytic sub-pixel coverage, fur-lobe LOD. FR7 gate:
  alignment-free texture statistics + blind A/B for micro-detail, FLIP only on aligned large regions, per component
  (SSS, specular, relief, hair) before the composite, several skin tones and views.
- FR9: posed/simulated bodies (agreed with the Characters thread): rest store, posed prism-tet shell from the skin
  solver, exact per-tet affine map for hits and SSS steps, blended per-vertex deformation gradient for normals,
  caches on rest facings, shell motion vectors.
- FR7: the R8 hero scene plus the finger macro gate (vs a matched-light photo and Mitsuba 3), after FR8 and FR9.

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

## FR2 done (surface tiles on field hits)
- `orrunrender.field_tiles`: channel specs, BC7 (mode 6 only, like the U1 encoder; others refused) / BC5 / BC4
  decoders bit-exact to U1's `blocks.py` (golden `tests/data/bc_u1_golden.npz`), the CPU reference read (`read`),
  and a stand-in bake (`surface_samples` + `bake`, the U1 least-squares method) so tests have exact values.
- Channels by name (agreed with U1): `colour` (bc7, srgb), `roughmetal` (bc5: x roughness, y metal), `occlusion`
  (bc4, optional), `normal` (bc5, facing frame: T = e_au made normal to n, B = n x T; z rebuilt per texel).
- GPU (`field_gpu.field_shade`): hit carries brick row, in-brick cells and local normal (`Hit.fb/fp/fn`). Missing
  tile -> nearest of 26 neighbours (packed-key binary search per store) -> the second facing's tile the same way ->
  the material's value. U1's reader uses the same order then the coarser level (U1 measured second facing 7-9 dB
  better than coarser level on SciFi Helmet; PR 354). The renderer uploads level 0 only. Atlases: colour RGBA8, the rest float16, plus
  per-texel spectral coefficients when spectral.
- Shading: colour replaces base colour, roughmetal the Principled roughness/metallic (`add_field` refuses roughmetal
  tiles on a non-Principled material), normal tiles bend the shading normal (kept valid against the geometric one,
  Cycles' ensure_valid_specular_reflection idea); new rays start on the geometric side. Occlusion is read but only
  applied with `Renderer(field_ao=True)` (indirect only, glTF's meaning), off by default: a path tracer finds the
  shape's own occlusion.
- Measured (U0 objects, analytic material, stand-in bake r = 8 at texel = cell; `bench.field_materials seams`):
  hard facing pick ties every blend+overlap combination within 0.1 dB, blending without an overlap bake loses up to
  2.8 dB -> `SEAM = 1.0` (hard), no overlap asked of U1. Reading tiles in sRGB (as U1 fits them) beats linear-light
  reads by 3.7 dB, so the spectral path blends per-texel spectra and adds the sRGB-vs-linear difference as three
  uplifted primaries (its colour = the RGB read's).
- Real-time cache mode reads the tiles in `surface_diffuse`; field cache entries still come in FR4.

## Edge data (owner chose "edge data in each brick"; U1 layout at a02778e) -> FR3
- `L0.edge_cell.u32` (sorted; brick * 512 + z*64 + y*8 + x) and `L0.edge_planes.u8` (10 B: count + convex/concave
  flag, 3 octahedral planes with offsets in +-2 cells). Inside an edge cell the distance is max (convex) or min
  (concave) of the planes instead of trilinear. FR3 (the U1 reader + golden file) reads it: the cell walk solves the
  ray against the planes in edge cells (exact, linear per plane) and takes the active plane's normal, so edges are
  sharp in hits and normals. U1 measured edge-cell error 0.085 -> 0.009 cell mean on the hard object.

## FR3 done (U1 reader, sharp edges, judge fixes)
- `orrunrender.field_store`: numpy-only reader of U1 `stream/1` "bricks" folders (version <= 1). Refuses unknown
  layer ops and codecs, sub-store paths leaving the folder, truncated arrays, unsorted keys, flattening layers on
  another grid. Golden store vs U1: distance 9e-9 m (object), 2.3e-8 m (layers, assembly); normals 0.026 deg;
  tile reads within 4e-5 of 255. `flatten()` resolves layers for the GPU (p99 0.11 cell vs the layered read; the
  dense top grows to take in layer surface past it); `field_instances()` gives the GPU instances.
- Sharp edges: CPU and GPU read edge cells by their planes (exact piecewise-linear root). Golden object vs the true
  model: surface p99 0.188 -> 0.043 cell, normal p99 50 -> 8 deg; GPU = CPU (t 0.0025 cell, normals 0.03 deg).
- Edge specks: `FieldHit.ng` (hit cell's gradient or the active plane) is the geometric normal; rays leave on its
  side and the shading normal is kept valid against it (`field_normals`, used by RGB, spectral and AOVs).
- The FR2 close-up "weave" was the shape, not the colour tiles: U1's mesh import used the nearest random surface
  sample as distance (up to 1/4 cell off), and normal tiles were baked in the mesh vertex-normal frame but read in
  the field-normal frame (7.8 deg median apart on SciFi Helmet). Fixed in U1's import: exact BVH distance
  (`materials.exact_mesh_distance`) and a "normal-axis" tile encoding (true normal in the facing's axes; the
  reader needs no surface normal). Smooth normals now use 8 cube corners 0.5 cell out (U0 smooth p50 0.44 -> 0.28
  deg). U1 is unmerged (PR 354), so "normal-axis" is a new value in the unshipped v1 format, not a migration.
- Tile filters across brick borders (`field_tiles.FILTERS`): clamped, bilinear (default), bspline, catmull-rom.
  PSNR on the hard object, tiles fitted for clamped (as U1 bakes): clamped 34.55, bilinear 35.53 dB. Fitted and
  read with catmull-rom: 38.11 dB (+2.6 over today's best) -> for the unified track: bake for the read filter and
  record it in the channel meta (a format addition with a version bump). Hero-prop 16x16 tiles not needed for the
  weave (it wasn't colour).
- Cycles comparison (`python -m orrunrender.bench.field_reference STORE PROP.gltf OUT`; same helmet from its glTF,
  same camera and lamps, 512 px, 256 spp; FLIP mean / on creases; specks per 1000 crease px, field vs Cycles):
  wide 0.020 / 0.027, 2.3 vs 2.4; mid 0.030 / 0.045, 3.2 vs 3.7; close 0.040 / 0.080, 4.9 vs 1.9 (fails).
  Noise floor (two Cycles seeds): 0.010-0.014. The close-up misses on a panel groove about one cell wide: normals
  20 deg off for a pixel either side of its creases (> 3 planes needed there). Where the smooth cube touches an
  edge cell it shrinks to 0.15 cell (`SMOOTH_H_EDGE`): pixels next to edge cells vs the mesh faces p50 1.95 ->
  0.92 deg, p90 18.6 -> 9.7; the groove's worst pixels stay (store resolution). A finer import to test hero-prop
  cells (step 0.5 and 0.375 texel) ran out of memory on the 16 GB cloud box (13.7 GB at kill): run it on the PC.
- Edge cells off the surface read U1's new true distance to the planes' solid (U1 c785811: nearest valid face,
  edge or corner; CPU vs a constrained solve 1.3e-7, GPU = CPU 1e-4 cell); the root solve keeps max/min of planes.
- FR2 judges' asks placed: denoiser, firefly clamp, filmic display transform -> FR4.

## FR4 done (light caches on brick facings, motion, firefly clamp, display transform)
- `cache.FieldCache`: one surface sample per level-0 cell the surface crosses (cell centre, Newton steps on the
  store's distance incl. edge planes, kept if it lands in its own cell; smooth local normal). A sample belongs to its
  brick's dominant facing (FR2's tile pick). Each brick facing holds R x R entries (R = 8, 4, 2, 1: the finest that
  fits `FIELD_CELLS` = 2^18 over all instances); a facing whose samples have a gap wider than `FIELD_GAP` = 2 cells
  along its axis gets a second R x R set (two sheets facing the same way in one brick: their light never mixes).
  Entries are per instance (instances of one store share the layout) and come after the triangles' and Gaussians'.
- Update (`cache_update_kernel`, `field_sites` = 1): every ray starts at a random sample of the entry's patch,
  weighted by whether the camera sees it within 3 patches (N9). N3b (`cache_sss_kernel`): walks start at a sample,
  0.05 cell under it, entered from the camera's side; field walk exits read the facing entry (`Walk.fb/fp/fn/fg`).
- Camera read (`field_smooth`): the 4 patches around the hit, bilinear across brick borders (the neighbour brick's
  same facing), skipping entries whose samples lie more than max(2 cells, half a patch) off the hit's tangent plane
  (other sheets, the far side of thin parts). `CacheData.f_smooth` 0 reads the own entry (measured equal at R = 8).
- Measured (48 px Cornell + ball, 32 updates, 16 spp, ball pixels, cached / uncached path trace): diffuse field 1.04-
  1.06 (R = 8 and 4; R = 2 1.16, so keep R >= 4 for curved hero props), mesh ball through the mesh cache 1.03; before
  FR4 (no entries) the field ball read 2.05. Subsurface ball through the N3b facing cache 1.05 vs mesh 1.02. Furnace
  0.799 for 0.8. Field entries vs the mesh ball's cells at the same points: 1.5-2% brighter.
- Known, not the field: rooms read ~3% bright in some layouts because ceiling cells beside the lamp catch its light
  (e up to 900 vs ~3 elsewhere) and the room's cell sizes change with the triangle budget (CACHE_CELLS). Mesh cache item.
- Subsurface on the field: the Renderer / add_field refusal lift and the walk entry under ng are the same lines as
  FR6's (5ffdab2), so the branches merge cleanly.
- Motion: `Renderer.move_field(i, matrix)` moves an instance (FieldUpload.set_matrix: world-to-local + TLAS refit);
  bricks, tiles and cache entries move with it. Each `render()` stores per-instance world-now -> world-at-last-render
  (`field_prev`); the G-buffer names each pixel's instance (`GBuf.ins`); the denoiser projects the point's previous
  position into the previous camera and tests history against the previous position and normal (history length on a
  moving ball ~2 after one move vs ~1 without). `FieldInstance.matrix_prev/next` (not saved) add instance motion to the
  Vector pass. Meshes and splats are still static in the renderer.
- Firefly clamp: `Renderer(clamp_indirect=10.0)` (Cycles' default) cuts light found past the first hit in the cached
  viewport frame (so the denoiser's input) to that luminance; path-traced, film and render_unbiased frames never.
- Display: `display.agx` / `to_display8` / `display_device` (AgX, analytic base curve; 0.18 -> 0.50, 1 -> 0.79,
  16 -> 0.996); the CLI's PNG uses it (`--view standard` for the clip); EXR and .npy stay scene-linear.
- Still to measure on the 4090: update cost per field entry (CPU: 0.44 s for 6.6k sites x 4 rays), the moving FLIP gate
  with field scenes, R for 1080p30 on a hero store.

## For FR5 (next)
- Read stores with `field_store.open_store(...).field_instances(matrix)`; the golden store stays the contract test.
- Speeds are CPU-only so far (one 512 px, 256 spp field render ~15-20 min on 4 cloud CPUs); measure on the 4090.
- The viewport frame goes through `display.display_device` on the device (no float read-back).
- Don't retry list (ROADMAP_FULL 2.1) applies.

## FR6 done (film mode: skin, relief, volumes, passes) - branch claude/project-thread-t30huj
- Subsurface and biophysical skin on field surfaces: the random walk runs inside the field (inside = negative
  distance) and leaves where it turns positive; entry steps under the geometric normal by min(RAY_EPS, 0.01 mfp).
  Skin tiles (`skin_epi`, `skin_derm`) replace the material's SkinParams per texel. Field surfaces still can't emit.
- Skin storage gate: BC6H vs f16 dE2000 per texel p99 1.5 (r = 8) / 0.80 (r = 16), rendered p99 0.87 at 1024 spp.
  Call (owner rule "more accurate by default", agreed with C1): hero stores f16, bc6h for body/LOD.
  Bench: `bench/skin_gate.py` (`data/skin_lab_jacobian.json`).
- Detail recipe = hit-time displacement: `recipe.py` (CPU reference), `field_gpu.recipe_h` / `walk_brick`'s displaced
  march (bounded step from per-brick H, L, then bisection), FD normal. GPU vs CPU: ridges 3e-5 mm, pores 1e-5,
  microrelief 1e-3 mm. Footprint fade uses the camera's pixel angle x the ray's own t (secondary rays fade less).
- Volumes (`volume.py`, `Scene.add_volume`, one per scene): Cycles' Principled Volume (pyro look in `pyro_volume`)
  over sparse 8^3 leaves, delta tracking with spectral weights, ratio-tracked shadows, HG NEE, blackbody emission
  (Planck spectrum in spectral renders). Closed-form tests: Beer-Lambert, absorption colour, furnace, fire,
  sun single scatter. The cached viewport (FR4/FR5) doesn't see volumes yet. Gotcha: never
  `wp.rand_init(wp.randi(rng))` - it replays the parent's stream (shadow rays re-drew their own collision: 2x dark).
- Passes: `volume_direct` / `volume_indirect` (EXR `VolumeDir`/`VolumeInd`) for paths that scattered first in a volume.
- Hero instances (bricks version 2, C1 reference `unified/bricks.py` on er4tid): `field_store` reads version 2
  (`instances.priority/cover/band`), `Store.distance`/`read` blend lerp(plain union, hero, w) lowest priority first,
  material pick at w >= 0.5; `Store.add_to(scene)` places them (`field_instances` refuses hero stores). GPU
  (`field_gpu._hero/_plain_cut/_band_march`): plain instances skip cover boxes, a hero's core (w = 1) is its own walk,
  the band is marched on the blended distance (point reads, bounded steps, bisection); hits within 1e-3 of the CPU
  surface (tests/test_field_heroes.py; 5e-3 where a store has only coarser levels: those aprons are f16). With heroes
  the upload also carries every store's levels 1..top, so band reads with no level-0 brick fall to the coarser level
  as the CPU does (a hero standing out of the body works). GPU limits: heroes must not overlap (refused), at most 8;
  tiles in the band come from one surface (w >= 0.5) instead of the lerp. Revisit at the FR7 finger gate if the
  wrist/neck band shows.

## FR9 done (posed bodies through shell maps) - branch claude/project-thread-29w7i9 (on FR6 t30huj + U2 nbemfu)
- `orrunrender.shell.ShellMap` (CPU reference + the shell's geometry): the skin sheet's triangles extruded into a
  prism shell (per-vertex depth under / height over), each prism cut into 3 tets by a global vertex-order rule so
  shared quads take one diagonal (tets meet face to face). `ShellMap.build(rest, tris, inner, outer, subdivide=1)` (defaults 2 mm layers);
  `pose(verts)` takes the solver's own vertices; `Scene.add_field(..., shell=sh)` (instances sharing one ShellMap
  are posed together, `matrix` places each store in the shell's rest world; heroes blend within their own shell).
- GPU (`field_gpu._shell/_shell_tet`): a posed tet is an exact affine map to rest, so the ray's piece in it is a
  rest-world ray with the same t; the shell's instances (plain or hero) are walked on it, clipped to the tet's span
  (widened by 1e-5 so shared faces leave no gap). Tets come in batches of 8 from the shell's BVH (no nested BVH
  queries). `ng` = the hit tet's map (the surface hit); the shading normal and normal tiles go through the blended
  vertex maps (`FieldHit.nm`, `Hit.fm`): continuous across tets.
- Renderer conditions: no tet facets in shading (test: the shading normal turns no faster at tet changes than
  inside a tet; the per-tet map jumps there); per-brick displacement bounds stay in rest space, and the upload refuses
  a shell that doesn't hold a store's surface with its deepest relief to spare (`ShellMap.coverage`, also catches
  self-overlap); recipe read at the rest point (seamless by construction); relief fades by the footprint in rest
  units (`tet_s` = cbrt det(posed -> rest)).
- Measured (CPU, finger capsule r 8 mm, 1 mm cell, 50 deg bend): GPU vs CPU reference t 2 um at 6 cm, normals
  < 0.1 deg; identity and rigid poses equal the plain/moved store (t < 1e-6). Geometry is piecewise linear, so the
  posed surface kinks at tet faces by the posed turn between neighbouring sheet triangles (sheet dihedral, p99 / max,
  posed finger): 9 / 21 deg (~26 um deep) on the solver sheet, 5.7 / 10.7 deg (~6.5 um) after the default 1 Loop
  step, 3.4 / 5.4 deg (~1.6 um) after 2. Shading never shows them; silhouettes may at macro, so macro hero stores
  take `subdivide=2`.
- Cost (CPU, 64 px, posed finger, ray rate vs the plain store): 0 steps 3.1x / 2.2x (1 mm / 0.5 mm layers), 1 step
  7.2x / 4.8x, 2 steps 26.7x / 13.8x. Rays pay per tet crossed, so thin layers and few steps win; the posed finger
  bench uses 0.5 mm layers. First cut was 2000x: nearest-first batches of 8 tets, walks started at the tet entry
  (not the ray origin) and stopping once a batch starts past the best hit. A tet-adjacency walk was rejected:
  posed shells overlap in contact and need the BVH order. 4090 numbers come from the renderer-bench step
  "FR9 posed body through a shell map" (`python -m orrunrender.bench.shell`).
- Layers: depth at most CURVE_SHARE of the radius of curvature, and at most 0.45 of the clear room to any other part
  of the sheet (probed in every direction, `_clear_kernel`), so side-by-side fingers' shells never overlap. In a pose,
  a crease tighter than at rest squeezes the layer (down to 2%) instead of folding it; an LBS pinch past that is
  refused with a count (`set_shell`; `Renderer.pose_shell` then keeps the drawn pose). The sheet itself maps the
  same either way. Hero blends read only plain instances of their own space (shell group): a shell's rest world and
  the posed world never mix. Upload coverage samples up to 200k surface cells; a cache site just outside every rest
  tet takes its nearest tet's closest point.
- Caches stay on rest facings; their update sites follow the shell (`shell_point`: rest-tet BVH point query, same
  barycentrics on the posed tet). Motion: `Renderer.pose_shell(k, verts)`; the G-buffer marks shell pixels
  (`SHELL_PIX`) with their previous position per pixel (`GBuf.prv`), the denoiser reprojects with it; the Vector pass
  uses `ShellMap.prev/next`. SSS walks trace the posed surface itself (world space, exact stretch), not rest space
  with a stretch factor: the walk already uses only ray crossings.
- Bench scene `bench.scenes.posed_finger` (capsule_mesh, field_capsule, bend). Tests `tests/test_field_shell.py`.
- Open: curved (non-linear) prism maps if 3 um kinks show at FR7; the denoiser compares a shell pixel's history
  normal as it is now (a fast-turning patch may restart its history); per-frame `set_shell` round-trips the arrays
  through the host (fine for one character, revisit for crowds).

## FR8 done (strand hair, branch claude/project-thread-p9aimc on FR3's nzespc)
- `orrunrender.strands`: `Strands` (Catmull-Rom or linear curves, widths per point, pigment per curve),
  `read_hair_usda` (the hair tool's BasisCurves export), `tessellate` (round cones within 5% of r from the curve),
  `StrandTree`/`StrandUpload` (one BVH, rides in `SplatTree.st`), `vellus()` on a field. Hit kind 4: prim = piece,
  `fn` = curve tangent, `fp.x` = radius. Skip index -2 - piece for rays leaving a fibre (`render.strand_skip`).
- Splat hair removed from the renderer (Gaussians.hair, surfel 3, capsule code, load_hair_splats).  The app's
  "Hair as Splats" export is retired too (export_hair_splats, splats_fixture, groom_small.npz); fibre_gaussians stays
  as the U0 size measure.
- Scale-aware offsets (FR3 handed this to FR8): `Hit.eps`; field hits leave at min(RAY_EPS, 0.05 world cell)
  (`field_gpu.EPS_CELLS`, `FieldTree.inst_eps`), and field_trace's tmin per instance is min(tmin, eps / 2).
- Reference: straight fibres render bit-identical to the old capsules; groom (800 strands) mean within 0.01%.
- Sub-pixel coverage: geometric widening (pieces widened to half a pixel for camera rays, coverage-weighted light,
  stochastic pass-through) was built, measured and DROPPED: unbiased only on sparse fibres; bands sink under skin
  (vellus loses coverage at the root) and overlapping bands pick the wrong fibre in dense hair; +7-18% noise on
  bright backgrounds, -45% on dark. Patch: project files orrun-fx/renderer/fr8/coverage-trial.patch. Point
  sampling stays; Huang's near-field coverage (footprint / radius) is the in-BSDF sub-pixel integration and its far
  field is the far-below-pixel (fur) lobe.
- Open: cubic intersector if memory needs it, fibre-volume LOD for dense far pelts (not needed yet),
  vellus look (pale fibres, specular) to be tuned against the owner's macro photos in FR7.

## C3 changes to FR9/FR6 code (characters thread, branch claude/project-thread-j89yjo) - docs/characters/C3.md
- Shell = two prism layers (inner layer -> sheet -> outer layer), 6 tets a triangle; shell vertices (3 v, 3)
  [inner, sheet, outer]. A rest sheet point now maps onto the posed sheet exactly (it landed up to 0.87 mm off in
  a fist with one prism through the thickness). `prism_tets(tris, nv, layers=2)`.
- GPU walk: each tet span overlaps its neighbours by `SHELL_OVERLAP` (0.002 mm, scaled by mm_unit): skin on a
  shared face fell between the float maps' spans (0.2 % pinholes in a posed fist, the CPU reference hit them).
- Dynamic wrinkles: per-brick-corner gains `b_wg` (rows x 8, vec2 creases/relief) read trilinearly in
  `recipe_h_at`; `FieldUpload._wrinkles` sets them from `ShellMap.wrinkle_gains` at `set_shell`, capped per corner
  by the room under the surface (`recipe.gain_cap` from `ShellMap.coverage(...)["brick_inner"]`), and widens
  `b_dh` with `recipe.gained_bounds`. A relief store carried by two shell instances is refused.
- `ShellMap.coverage`: per_brick sampling (upload: COVER_PER_BRICK 64 cells a brick), clearance from the built layers, Newton steps at most a cell, non-converged samples dropped
  (band-edge cells were flung far away and read as outside). Clearance from per-corner layer heights.
- `ShellMap`: `_untwist` (rest), `_squeeze` (posed; one keep share for both layers), `stretch`, `wrinkle_gains`,
  `corner_gains`, `closest_on_rest`; `_clear_kernel` allows for the normal's turn at coarse kinks.
- Brick-core Rust port (thread cmsg_01RzvKMkekWVp91W5rw6M3XHU6kx7FHzw2E1yhobrBsPo7): C3 adds no brick build or
  edit code; `recipe.gain_cap`/`gained_bounds` are read-side helpers using `Level.find` and corner keys.

## FR8 + FR9 on Slang (Vulkan), branch claude/project-thread-euaily
- Strands: `slang/strands.slang` (PR 406's ray-relative round cones as procedural AABBs under their own TLAS, inline
  ray query; the 4090 Vulkan driver has no LSS curves) and `slang/hair.slang` (hair.py's Huang BSDF line for line, same
  PCG streams). FR8's scale-aware offsets: `InstInfo.eps`, per-instance tmin.
- Shells: in `slang/field.slang`. Plain instances trace under mask 0x01; shell-carried ones (0x02) are reached only
  through their posed tets (`g_shell_tlas`, one BLAS a shell): each candidate tet walks its shell's rest-world
  instances on the clipped rest ray (nested ray query) and commits. `FieldHit.nm/tet`, `field_shade_nm`,
  `shell_moved`; `SlangRenderer.pose_shell`. Field instance = `CandidateInstanceID() & 0xFFFFF` (viewport LOD encoding).
- Lavapipe vs Warp CPU, same seed (tests/test_slang.py): furnace tuft, groom on a field head, vellus at finger macro
  under 1% of pixels apart (fibre edges); bent finger and a re-pose within 3e-7. 4090 gates: tools/slang (FLIP at
  Warp's floor for fr8_* and fr9_*, groom >= 5x, posed finger >= 2x).
- Not on Slang yet (Slang film mode): relief fade through shells (tet_s), hero instances inside shells, mesh lamps for
  hair NEE (sun only today), SSS skin; scenes in `bench/slang_scenes.py` use the sun until then.
