# Sparse and sleeping solvers

Every solver should spend time and memory only where something happens: not on a settled pile of rubble,
not on empty air inside a big domain, not on hair that hangs still. This page is the audit of every solver
(Dec 12, 2026), what each one wastes today, and how each fix is built and gated. It is written for the
"living town" north star (a whole town, live, around 10 billion splats and polygons, see
[NATIVE_CORE.md](NATIVE_CORE.md) on the
[compiled core branch](https://github.com/ArcNyteCreations/orrun-fx/pull/147)): in a town nearly everything is
still nearly all the time, so a solver whose cost follows the scene's size instead of its activity can't get
there.

Three tools, in the order to reach for them:

1. **Sleep**: a part that has been still for a while stops being solved, and wakes on contact or force.
   Exact in the sense that matters: a sleeping part does not move, and while nothing sleeps a run is
   bit-identical to a run with sleeping off.
2. **Active region**: work is launched only over what is awake or near something awake (islands, tiles,
   fibres, chunks), never over the bounding box or the whole object list.
3. **Sparse storage**: memory follows the active parts. No dense array over the whole domain, not even an
   index.

## Rules for every solver

- **Identical while nothing sleeps.** A scene where nothing qualifies for sleep gives bit-identical
  results with sleeping on or off (CPU, and GPU in repeatable mode). Each PR has a test for it.
- **Wake before it matters.** Waking runs on the device, inside the frame, before the solve that needs
  the part (rigid: right after collision detection). Deciding to sleep runs on the host once a frame,
  between frames (`end_frame`, called by the scheduler outside any recorded frame graph), so frame graphs
  keep working.
- **A sleeper keeps what it reads out.** Joint and glue forces, stats and caches keep the values they had
  when the part fell asleep.
- **Measured gate.** Each PR shows speed and memory on a busy scene, before and after, with
  `check_speed`/`assert_fast` limits (warn-only on pull requests, as every speed limit).
- **Old shots replay as saved.** `Settings.sleep` is on for new scenes. Scene format 2 adds it; files of
  format 1 and older load with it off ([SCENE_FORMAT.md](SCENE_FORMAT.md)).

## The audit

Measured on the cloud CPU machine (4 cores), main at 554cd51, best of a few runs. GPU numbers come from
the 4090 gate runs listed in each PR.

| Solver | What it wastes today | Measured | Fix | PR |
| --- | --- | --- | --- | --- |
| Rigid (Newton XPBD), incl. fracture pieces, glue, joints, debris | Solves and collides every body every substep, settled or not | 128 boxes, settled pile: 34.8 ms a frame, the same as while they fall (37.6 ms) | Sleeping islands: still bodies become kinematic, the broad phase drops sleeper pairs, glue skips sleeper bonds | done |
| Gas / pyro (sparse 8³ tiles) | The tile **index** and its upkeep are dense: `tile_map` is one int per tile of the whole domain, rebuilt with a dense dilation and uploaded every step | Same plume: 4 m domain 112 ms a step, 100 m domain 232 ms (bookkeeping 55 ms, `binary_dilation` most of it). A 1 km domain at 10 cm needs a 7.8 GB map | Flat device map over the active tiles' box only (two-level VDB-style blocks on the host), dilation over active coordinates only | done (fixed Dec 13: the first two-level device lookup cost 29 %) |
| SPH fluid | Every particle tests every collider every substep (`k_box_collide`, `k_hull_collide` loop over all) | 3,240 particles: 1 box 148 ms of fluid a frame, 100 boxes 246 ms, 400 boxes 450 ms, though no box is near the water | Collider BVH: each particle visits only colliders whose bounds it touches, in the same order (bit-identical) | done |
| SPH fluid, settled pool | A still pool keeps full density/force passes | (follows particle count) | Not slept: pressure needs every neighbour. Later: frozen "calm" regions in the living town via view/influence activation (below) | later |
| Cloth (Newton VBD) | Every garment, strap and hardware piece is solved every substep, hanging still or not | (follows particle count) | Per-object sleep: a still piece's particles become inactive (VBD treats them as fixed), wake on collider motion or contact | done |
| Cloth (ZOZO, hero) | Runs in its own process, one solve for all cloth | n/a | Skip whole frames when every garment and collider is still; inside ZOZO only with our fork (zozo-fork), later | later |
| Metal sheets (own XPBD shell) | Every sheet every substep, dented and still or not | (follows vertex count) | Solver sleeps once every sheet is still; wakes when a collider comes near | done |
| Hair and fur (fibre solver, one thread per fibre) | Every fibre every substep, hanging still or not | (follows fibre count) | Per-fibre sleep inside the kernel: a still fibre returns at once, wakes when its root or the body moves | done |
| Muscle rods (splatchar MuscleSim) | All 7,810 knots every substep even when the pose holds | full body 160 ms a frame on CPU, 5.5 ms on the 4090 | Skip the frame when the pose and activation hold and the knots are still | done |
| Field modeling | Already sparse: 8³ bricks touching the surface | n/a | Nothing to do now | n/a |

## Muscle sleeping

`splatchar.flesh.muscle_sim.MuscleSim`. When the pose (bone transforms) and the activations are the same as
last frame and every knot has moved slower than 5 mm/s for 0.25 s, the sim sleeps: `set_pose` and
`step_frame` return at once and the knots stay where they are. Any pose or activation change wakes it in
the same call, before the solve. A full body keeps 2-3 mm/s of contact jitter forever, so the speed limit
sits above that. `MuscleSimSettings(sleep=False)` turns it off.

Gate (CPU, full body, 710 muscles, 7,810 knots, held pose): 181 ms a frame before, 0.008 ms asleep; the knots
differ from a never-sleeping run by at most 0.45 mm (the jitter it stops).
## Metal sheet sleeping

`solvers/metal_shell.py`. When every vertex of every sheet has moved slower than 1 mm/s for 0.5 s the
metal solver sleeps: `step` returns at once and the dents stay as they are. `set_colliders` wakes it when
any collider moving faster than 1 mm/s will reach the sheets' bounds within two frames
(`coupling.interfaces.moving_near`), so the sheet is awake before the hit, not after. A block falling from
4 m leaves a plate asleep until it is close; the landing matches a never-sleeping run (block within 1 cm,
fold within 20 %).

Gate (CPU, 8 welded plates at 3 cm, still): 4,363 ms a frame before, 0.1 ms asleep.

## Cloth (VBD) sleeping

`solvers/cloth_vbd.py`. Each garment, strap or curtain whose particles have all moved slower than 2 mm/s for
0.5 s sleeps together with every piece whose bounds touch it (one island): its particles lose
`ParticleFlags.ACTIVE`, which VBD treats as fixed, and their velocity is zeroed. A gas field in the scene or
moving hardware of its own keeps a piece awake. Any collider that will reach the cloth within two frames
(`moving_near`) wakes everything before the contact. When every piece sleeps and there is no hardware, the
step returns after driving the mirrors, and `reaction_forces` gives the last result.

Gate (CPU, 4 still curtains): 894 ms a frame before, 0.2 ms asleep.

## Hair sleeping

`hair/solver.py`, Fibre Solver node version 3 (versions 1 and 2 never sleep, so old scenes replay as saved).
Sleep is per fibre, inside the one-thread-per-fibre kernel: a fibre whose points have all moved slower
than 1 mm/s for 0.5 s stops and returns at once on later substeps. It wakes when its root moves or turns,
when the body moves, or when gravity, the wind or the air drag changes. Sleepers also wake when the gas wind at any of their points changes by more than 5 cm/s (checked in the
kernel against the wind they fell asleep in), and when hair touching hair or cloth over the hair sets any of
their points moving (a small kernel after those passes). Nothing sleeps while fibres singe (heat changes
their rest shape).

Gate (CPU, 20k resting guides): 387 ms a frame before, 1.2 ms asleep. Results match exactly until the
first fibre sleeps.

## Rigid sleeping

`solvers/rigid_sleep.py`. A body is quiet when its speed is under 2 cm/s and 0.1 rad/s at the end of a
frame and it moved less than that over the frame. Islands are built once a frame from the last contacts,
unbroken glue bonds, joints and what already sleeps together (connected components). An island where every
body has been quiet for 0.5 s falls asleep: flagged kinematic, velocity zero. Newton then gives it infinite
mass in contacts, does not integrate it, and its broad phase (`include_static_kinematic_pairs=False`) drops
every sleeper-sleeper and sleeper-ground pair, which is where a pile's cost was.

Wake, every substep on the device: an awake body in contact with a sleeper wakes the sleeper's whole
island before the solve; a coupled force (water, cloth) that differs from the one it fell asleep under by
more than a tenth of its weight wakes it too. Glue between two sleepers is not solved and keeps its last
force reading, so a hanging sign's bolts still report its weight.

| Settled pile, CPU | Awake | Asleep |
| --- | ---: | ---: |
| 128 boxes in two layers, ms a frame | 34.8 | 3.7 |
| 36 boxes (the `serial` speed test), ms a frame | 8.0 | 1.3 |

Memory: 40 bytes more per body (sleep state, island, quiet time, force it fell asleep under). The pod crash
gate (rigid, SPH, gas) runs on the 4090 with every merge to main; its pass 1 time is the busy-scene number.

Tests (`tests/solvers/test_rigid_sleep.py`): identical while nothing sleeps; a pile sleeps and rests where
it would awake (2 mm); a dropped box wakes the pile and lands on it (5 mm of the awake run); a coupled force
wakes a sleeper; a glued wall sleeps whole and still breaks when a slug lands on it; frame graphs replay
sleeping exactly; reset wakes everything; old files load with sleep off.

## Gas tile index

`gas/grid.py`. The tiles were always sparse; the index was not. On the host, tile slots now sit in two levels
like OpenVDB: a coarse map with one int per block of 16 x 16 x 16 tiles (128 voxels a side), and for each block
that holds an active tile a 4,096-entry slot table. Tile bookkeeping (`wanted_tiles`, the one-tile pad,
`set_tiles`) works on the active tiles' coordinates only; the dense `binary_dilation` over the whole domain is
gone. Slots are still handed out in domain (C) order, so results are bit-identical to the dense index (same hash
of every field after 30 steps).

Kernels used to see one flat map over the box round the active tiles. **Lesson (Dec 13):** the first version
looked tiles up in kernels through both host levels. That second, dependent read, and even a uniform branch
between a flat and a two-level lookup, made every gas step 23-29 % slower (pod crash gate on the 4090: pass 1
48 -> 55-59 s per half second; CPU bench 1.09 -> 1.40 s a step). The voxel lookup runs for every neighbour of
every voxel in every kernel, so it must stay a single read.

**Hash and neighbour table (Dec 19, B2a, docs/plans/sims-gas-b2a.md).** The box map is gone. Kernels get a hash
of the active tiles (open addressing, 4 ints per entry: tile x, y, z, slot; linear probing, load at most 1/2,
built in domain order so it is the same every run, `tiles.build_hash`) and a table of each slot's 26 neighbours
(27 ints per slot, -1 for an inactive tile). Stencil lookups (pressure, divergence, gradient, flux advection,
diffusion, buoyancy, vorticity, kinds: anything within 8 voxels of the thread's own voxel) read the neighbour
table with `index_n`: one read, no branch, the same depth as the old map. Semi-Lagrangian back-traces and
samples (`index`) read the table when the point lies within one tile of the thread's tile and probe the hash
otherwise; kernels with no home voxel (box drag) always probe. The multigrid transfers read a parent slot per
fine slot and 8 child slots per coarse slot; coarse levels persist and follow the fine tiles with `set_tiles`
instead of being rebuilt. The index buffers stay on the device and a tile change writes only the entries that
changed (one scatter dispatch), so a change costs the change, not the index. Slots are unchanged (persistent,
lowest free first, new tiles in domain order), so every field is bit-identical to the box map
(`python -m orrunfx.gas.index_gate`: field hashes of 8 scenes, every field and coarse level, both engines). The
Warp twin probes the hash for every lookup (it is the CPU reference). Index memory: ~190 B per active tile
(hash 32, neighbours 108, coordinates 12), whatever the distance between fires (test: two campfires 1 km apart
on a diagonal, < 100 kB; the box map was ~100 MB). Lavapipe, smoke column dx 0.04: 0.164-0.171 s a step before,
0.155-0.159 s after; building the kernels takes ~0.8 s longer (the hash probe in the advection kernels).
GPU (MoonHome RTX 4080, slang-render run 50528490588, `gas/index_gate_gpu.py`: branch and main in turn on one
GPU): all 8 gate scenes bit-identical to main. Step times on that Windows PC were too noisy to rank by medians
(the same build swung 40-470 ms a step between two passes); the fastest step of each pass, main against branch:
plume column dx 0.04 27.8 / 38.9 ms against 18.2 / 25.0 ms, dx 0.02 47.2 / 450 ms against 27.9 / 355 ms, so the
hash index is not slower on the GPU either.

| Same plume (CPU, dx 0.1 m) | Index before | Index after | Bookkeeping before | Bookkeeping after |
| --- | ---: | ---: | ---: | ---: |
| 4 m domain | 0.0 MB | 0.1 MB | 0.9 ms | 0.9 ms |
| 100 m domain | 7.8 MB | 0.1 MB | 55 ms | 0.9 ms |
| 1 km domain | 7.8 GB (could not run) | 2.0 MB (host) + the plume's box | n/a | 1.0 ms |

Sealed pockets (Dec 19): the pressure solve's sealed-pocket check (`tiles.sealed_pockets`) now labels each
face-connected group of active tiles in its own box instead of one box round all of them, so two far fires cost two
small boxes. Same pockets (test compares with the one-box labeller). Host time, 2 plumes of 7 x 7 x 7 tiles
(CPU, scipy): 10 tiles (8 m) apart 162 -> 42 ms, 125 tiles (100 m) 46 -> 11 ms, 500 tiles (400 m) 154 -> 14 ms. A
group that is itself long and thin still gets a big box.

The device map upload and the coarse-level rebuild that P0 left are gone with B2a (above). B2b (Dec 21) removed
the rest: the host's block map is a dict of the blocks that hold tiles, tile coordinates are signed and unbounded
(keys of 21 bits a side), and only closed sides are walls (gas.slang `beyond`, its Warp twin the same). The
multigrid level count follows the larger of the nominal box and the tiles' own extent, so a box-sized scene keeps
the levels it had. Gates in tests/gas/test_open_domain.py; an open domain whose smoke stays inside the old box
gives the old boxed result bit for bit on both engines (index_gate scenes run on main and the branch).

## SPH colliders

`solvers/sph_fluid.py`. With 8 or more colliders, their bounds go into a `wp.Bvh` refit every substep, and each
particle walks only the colliders whose bounds hold it, lowest index first (`_next_collider`), which is the
order of the old loop over all of them, so results are bit-identical (tests compare both paths on boxes and on
glass shards). The bounds must hold every point a particle counts as touching: for a fracture piece that is
its hull with every face moved out by the particle radius, whose sharp corners reach much further than the
radius (`padded_radius`; a plain radius pad was not exact).

| 3,240 particles, CPU, fluid steps per frame | Before | After |
| --- | ---: | ---: |
| 1 box | 148 ms | 148 ms |
| 100 boxes away from the water | 246 ms | 154 ms |
| 400 boxes away from the water | 450 ms | 163 ms |

Left for later: the hash grid's table is sized by the tank (one cell per smoothing length per axis), which only
matters for town-sized tanks; it waits for the compiled core's particle chunks (sorted by cell) so the neighbour
search and the collider walk can both use chunk bounds.

## View- and influence-driven activation (living town)

Tora (Dec 12): in a whole town, simulations should use the GPU only when they are in view, or when they
would affect something in view. Sleep handles what is still. This handles what is busy but off screen: a
fire two streets away, a river behind the camera, a crowd in another district.

**Relevance.** Each frame, every active region (rigid island, gas tile block, SPH 64K chunk, cloth or hair
object, character) gets a relevance:

- **in view**: its bounds meet any open view's frustum (all viewports and the render camera, with a margin
  of one second of its own motion);
- **influencing**: it can reach something in view within the look-ahead time, through the same links
  sleeping uses (contacts, bonds, coupling rules) or by its own reach: gas plume speed times look-ahead,
  fluid flow speed, a falling body's path. Found by growing the in-view set over these links (a breadth-first
  pass over regions, cheap because regions are coarse);
- **dormant**: neither.

**What dormant regions do**, chosen per object (`offscreen` setting), with a safe default per solver:

| Policy | What happens off screen | When it comes back | Default for |
| --- | --- | --- | --- |
| `freeze` | Not stepped; state kept as it is | Continues from where it stopped (its clock is behind, which nobody saw) | rigid islands, cloth, hair, characters standing |
| `proxy` | Stepped by a cheap stand-in: coarse gas grid (2x voxel), 1/8 of the SPH particles, a looped cache of a steady fire | Full detail re-seeded from the proxy (gas upres from the coarse grid, particles re-sampled) | gas, liquids that flow (rivers) |
| `catch_up` | Not stepped; time missed is recorded | Simulated forward over the missed time in big steps before it is shown (budgeted per frame, shows a "catching up" badge) | slow processes: settling, burning down |
| `always` | Always stepped | n/a | anything a shot depends on (hero objects) |

**Consistency rules.**

- Sim data stays the truth: render culling and LOD never change a simulation (as before).
- **Repeatable runs and caches for renders ignore views**: every object in the shot's camera path is
  `always` for that run, so a film frame never depends on where someone happened to look while working.
  View-driven activation is for interactive work and live towns.
- An object waking from `freeze` or `catch_up` is woken one look-ahead before it enters view, so it is
  never seen jumping.
- Influence is conservative: when in doubt (unknown coupling, a scripted force), a region is relevant.

**Where it lives.** A small `core/activity.py` keeps the region list and relevance, fed by the viewport's
open views (the UI concept's views = cameras) and by each solver's `regions()` (bounds, speed, links).
Solvers take a `set_relevance(mask)` and skip dormant regions the same way they skip sleepers, so the
kernels need no second mechanism. With the compiled core's 64K chunks and streaming store
([NATIVE_CORE.md](NATIVE_CORE.md), phases 2 and 4), a dormant region's state can also leave VRAM (and RAM)
and stream back before it is relevant again; that is the step that makes a 10-billion-element town fit.

### Built so far (Dec 13): freeze, for rigid islands and gas domains

`core/activity.py` (`Activity`, `relevance`, `Regions`), owned by `Simulation`, run by the scheduler between
frames right after the solvers' sleep decisions. `Simulation.set_views(view_projs, lookahead=1.0, always=())`
takes the open views as 4x4 view-projection matrices; an empty list runs everything again. Regions so far:

- **rigid**: one per busy island (contacts, glue, welds; sleeping bodies are not busy), box = bodies' reach,
  speed = fastest point. A dormant island is frozen: flagged kinematic with its velocity saved, so it hangs
  where it was; once relevant it gets its velocity back and carries on. Frozen bodies never count as still
  (they do not fall asleep while frozen).
- **gas**: one per domain (one pressure solve, so it runs or freezes whole): the smoke's box plus active
  sources, speed = fastest flow plus wind. A dormant domain skips its steps and keeps its state.

Without views, and in repeatable runs (`set_views` returns False there), nothing changes: same results as
before. In view, a region runs as it would alone (village A matches a run without views to 1e-6).

Gate (CPU, `tests/solvers/test_activity.py`): two villages 100 m apart, falling boxes in each and a fire in
village B; the camera on village A. **466 ms a frame with every region running, 36 ms with B frozen.**

### Policies and more regions (Dec 13, second step)

`Simulation.set_views(views, policies={"gas": "proxy", "fluid": "catch_up"})` picks a policy per solver
(`Activity.policies`; they stay until changed, `always=` is per call). A solver lists what it can do in
`offscreen_policies`; anything else falls back to `freeze`, which stays the default everywhere until the
proxies are judged against full runs on real shots.

| Solver | Regions | Policies |
| --- | --- | --- |
| rigid | busy islands | freeze |
| gas | one per domain | freeze, catch_up, proxy |
| SPH liquid | one per tank (particle chunks come with the compiled core's store) | freeze, catch_up |
| VBD cloth | one per garment or strap (none while sewing) | freeze |
| hair | one per hair object | freeze, catch_up |
| characters | one per character | freeze, catch_up |

- **catch_up**: frozen the same way, the missed time is counted between frames (a replayed frame graph runs
  no Python), and once relevant the solver runs it at its own stable step, at most `catch_up_frames` (4)
  missed frames per shown frame, between frames, with colliders and sources as they are now. The liquid
  drops the reaction pushes of caught-up time (the bodies did not step through it). `stats()["activity"]`
  shows `catching_up` seconds. Not "big steps", as first planned: every solver here has a stability limit.
- **proxy (gas)**: the same grid with few big steps: up to 4 voxels a step (`PROXY_CFL`; the tile margin is a
  whole tile, so nothing leaves the active tiles), and a slow plume steps only every 2 to 4 frames with their
  time added up (`PROXY_STRIDE`). The fire keeps its clock and roughly its heat; on CPU a proxy frame costs
  well under a full one. A coarse grid with upres on return (less memory) waits for the streaming store.
- **characters, freeze**: the flesh stops; once relevant it jumps to the pose of now and settles in one frame
  (as at frame 0), a look-ahead before it is seen. catch_up runs the missed flesh frames instead.
- **cloth**: a frozen piece's vertices are inactive (like sleep) with its velocity kept aside; frozen pieces
  never count as still, so they never fall asleep while frozen.
- A solver whose frame changes (the liquid freezes or thaws) makes the scheduler record its frame graph again.

Tests: `tests/solvers/test_activity_policies.py` (each policy and region kind, fall-back, no views = no
change).

Next: the viewport feeding its views (Stage UI, off-by-default "Simulate only what's in view (preview)"),
ZOZO frame skip, SPH particle chunks and a liquid proxy, and dormant chunks leaving VRAM with the compiled
core's streaming store.

## Order of work

1. This audit (docs).
2. Rigid sleeping, incl. fracture, glue, joints (largest scenes are rubble).
3. Gas sparse index (the only place where memory follows the domain size).
4. SPH collider BVH and hash grid size.
5. Hair per-fibre sleep, muscle frame skip, cloth VBD per-object sleep, metal sheets.
6. Activity regions and view/influence activation (`core/activity.py`), first for rigid islands and gas
   blocks, then the rest; then streaming dormant regions out with the compiled core.
7. ZOZO frame skipping; sleeping inside ZOZO only in our fork.

Each step is its own PR with its own gate; nothing here is estimated in calendar time.
