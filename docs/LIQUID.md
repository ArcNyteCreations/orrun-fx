# Water (FLIP liquid)

Water that splashes, pours and floats things, simulated on the sims' GPU kit (simkit: Slang on Vulkan) and drawn as
a surface: refracting, and tinted by depth in film renders. Phase L1 of [plans/sims-liquid.md](plans/sims-liquid.md).
It is the only liquid: the older particle fluid (SPH) is gone, and scenes made with it open with Water in its place (format 52).

## Using it

- **Add > Water** puts a column of water against the tank's -x wall (it breaks like a dam) or, with no tank, a
  1 m pool block on the ground. Nodes: **Water** (shape, box, velocity, cell size, density, Splash, ground, kill
  height) into a **Liquid Solver**.
- There is **no domain box**. The grid follows the water (sparse 4x4x4-cell blocks found through a hash table), so
  water can run off a ledge and across open ground for as far as it goes. What holds it is colliders: the tank,
  the ground plane (Ground, when there is no tank), rigid boxes, field parts, characters' meshes. Two limits stop
  runaway water: the **kill height** (particles below it are gone) and the particle pool (it grows as needed).
- **Splash** is the FLIP share (0.9: lively; 0 is APIC, calmer).
- **Thickness** (viscosity, Pa s) makes oil (0.1), honey (10) or tar (100 and more); water stays at 0. **Surface
  tension** (N/m, water 0.072) pulls drops round, with a **contact angle** at walls (under 90 degrees wets, over 90
  beads). It only shows on drops and ripples a few cells across; at a 1 cm cell leave it 0.
- **Cell size** sets the detail: 1 cm for close shots, 2-4 cm to block a shot out. Particles: 8 a cell.
- Still water **sleeps** after a second at rest (no work at all) and wakes when anything moves in it; off screen it
  freezes (activity regions, [SPARSE_SOLVERS.md](SPARSE_SOLVERS.md)).

## How it works (`src/orrunfx/simkit/shaders/flip.slang`, `src/orrunfx/flip/core.py`)

FLIP/APIC on a staggered grid with quadratic B-splines, the free surface from a phase field (the particles' mass per
cell, Phase-Field-FLIP, Braun, Bender and Thuerey 2025) with a ghost-fluid pressure boundary, and pressure by
Jacobi-preconditioned CG run wholly on the GPU (iterations stop by setting the next dispatches to 0 groups).
P2G sums are fixed-point int64 atomics and the CG's dot products deterministic tree sums, so a run repeats bit for
bit and resumes from a checkpoint bit for bit.

- APIC's affine matrix is fitted about the centre of the faces actually used: at a wall or the free surface the
  stencil is cut, and the textbook formula then turns a uniform flow into a false shear that feeds energy in (a dam
  break ran 15x too fast before this).
- Spray: a particle whose cell phase falls under 0.3 flies ballistically with air drag and rejoins where it lands.
  The phase is read where the particle was at the substep's start (read where it moved, the leading face of any
  fast blob looked like air and a thrown bucket turned to spray).
- Floating things: the water's pressure is sampled on each box's own surface (points half a cell apart, pressure
  extrapolated from one and two cells out), not on grid faces, which count a footprint up to a cell too wide.
- The coupler hands over at the rigid bodies' rate (24 a frame); the water steps only when its own CFL limit is
  due (at most every 1/60 s), and its forces hold in between.

## Foam, bubbles and fine spray

**Foam** on the Water node (0 none, 1 plenty) adds a layer the water carries but does not feel
(`src/orrunfx/flip/foam.py`, after Ihmsen et al. 2012). Air goes in where the flow shears hard next to the surface
(0.3 to 1.5 m/s across a cell, in water moving faster than 0.6 m/s) and where droplets land. What it makes is spray in
the air, foam at the surface (it rides the water and fades over **Foam lasts** seconds) or bubbles inside (they rise at
0.25 m/s and do not fade until they reach the top), decided each step by the water round it. Slots are handed out by
prefix sums, so it repeats bit for bit and resumes from a checkpoint. At most 200,000 at a time. It is drawn as white
specks (`<name>::foam`); hiding the water hides them. **Foam starts at** is the water's speed it takes (lower it for small,
close shots), **Bubbles rise** their speed, **Most foam** how many specks there can be, and **Show spray** and **Show
bubbles** leave those kinds out of the picture.
In open water, foam that leaves the patches of full water rides on with the sea or the river.

## Steps and the drawn surface

**Cells a step** (1) is how far water may move in one step: less is more exact and slower. **Most steps a frame** (500, 0 no
limit) keeps a frame from taking for ever when something flies off. **Surface thickness**, **Surface smoothing** and
**Surface detail** shape the drawn surface only; they never change how the water moves. In files from before scene format 32
the waves stay round and the steps have no limit.

## Thick liquids and surface tension

- **Viscosity** is implicit, so honey takes no smaller steps: pressure, then the full viscous stress on the faces in
  Batty and Bridson's (2008) variational form (coiling and folding need the full stress, not a blur of the velocity),
  then pressure again. Liquid grips walls (no slip). Particles beside a wall spread a sixth of their volume into it;
  the solve counts that share back, without which the grip was a sixth too weak at any resolution. Its stop test
  weighs each face by the liquid it carries (nearly empty faces settle last and move nothing).
- **Surface tension** is a pressure on the free surface, sigma times the curvature of the smoothed phase field, in the
  same ghost-fluid boundary the pressure uses; steps are held to the grid's shortest capillary wave. The contact angle
  turns the surface's normal at walls.
- Both are off at 0: no memory, no work, and the same result bit for bit as before they existed.
- Limits: a wall that cuts through cells grips up to 9 % off (1 % on the grid); a drop needs 6 cells a radius, and at
  that size its period is 9 % long and a 60 degree contact angle settles nearer 45.

## Liquids that harden

With **Hardens as** (a metal, or ice for water) and a **Temperature** over its melting point, the liquid is hot
(`src/orrunfx/flip/heat.py`). Every particle carries its heat; the heat spreads through the liquid by conduction, leaves
its surface into the air by convection and radiation, and goes into the floor, the tank's walls, rigid bodies and moulds
it touches by contact (W/(m^2 K)). At the melting point it gives up its latent heat before it gets colder, so metal
waits there while it sets. It thickens on the way, and what has set stays where it is and is a wall to the liquid behind.

- **Liquid From Points** (`liquid_points`) turns points with mass and birth into liquid that falls in drop by drop: metal
  that Field Melt melts (`field_pour`). The drops come in to a particle of their mass.
- `field_harden_from_sim` turns what has set into a solid part of the same mass, and a **Field Collider** with a
  temperature is a mould.
- One Liquid Solver holds one liquid, so metal and water cannot share a scene. Set metal does not melt again, and what it
  touches does not warm up. Water that hardens never sleeps.
- Checked against theory (tests/flip/test_heat.py): conduction follows Fourier and loses nothing; a thin pool of
  aluminium on a cold floor sets when the energy balance says; a run goes on from a checkpoint bit for bit.

## Ocean

**Ocean wind** on the Water node (or Add > Ocean) makes it open sea, still water at the box's top
(`src/orrunfx/flip/ocean.py`): things float, splash and make foam in it as in any water, and the sea is drawn round them.

- **Waves.** The heights follow the JONSWAP spectrum for the wind (m/s, 10 m up) and the distance it blew over
  (**Wind's run**), lowered in shallow water (TMA, **Sea depth**), spread round the wind's direction as Hasselmann
  et al. 1980 measured; formulas as collected by Horvath 2015, summed with FFTs (Tessendorf 2001) over three patches
  that repeat at different lengths. 10 m/s over 50 km: 1.45 m waves, 38 m long. Phases come from the seed.
- **Where it is simulated.** See "Open water" below: there is no box to set. Waves shorter than 8 cells are left out of
  the simulated water and the sea alike. One water per Liquid Solver, no tank object.
- **The waves' shape.** **Wave height** scales them all. **Choppiness** sharpens crests and flattens troughs by Stokes'
  second order, (h |k|h - D . grad h) / 2 with D the water's sideways motion (1 as at sea, 0 round waves; the sea's level
  and height stay). **Smallest wave** leaves out shorter ones. **Waves follow the wind** and **Waves against the wind**
  change the measured spread (1 is the measurement), and **Peak sharpness** is JONSWAP's: 1 gives Pierson and Moskowitz's
  fully grown sea, 7 nearly a swell.
- **Whitecaps** (`flip/whitecaps.py`): foam where a crest falls faster than a share of gravity. The share is set so that
  the foam covers as much of the sea as this wind does (Monahan and O'Muircheartaigh 1980: 1 % at 10 m/s, 4 % at 15).
  **Whitecaps** scales it.
- **Files from before scene format 32** keep their tank: the Water's box is the piece of sea simulated, on the ground at
  z = 0. Its sides and floor move as linear wave theory says the sea does there (depth counted from the moving surface,
  Wheeler 1970), and the two cells round it are refilled each substep. The scene setting `open_water` turns the new way on.
- **Limits.** The drawn sea does not feel what happens in the simulated water (a wake ends at its side). Its waves
  stay a height over each place, so a crest can be sharp but not curl over; full water does that.

## Open water

The sea and rivers are simulated in full only where something happens (`src/orrunfx/flip/patches.py`): in square tiles
round every solid in or near the water, before it gets there, and, in rivers, where the water falls or breaks. Tiles
that touch are one patch. They follow what moves, go deeper with what dives, and go again 3 s after the last thing
left. With nothing in it the sea costs no particles.

- **Size.** By default a patch reaches past a thing by its own size, at least 12 cells; **Full water round things** asks for
  more, in metres. It is as deep as the thing and the waves need, not as the sea is (deep water adds pressure rounds, not detail).
- **At its edges** the two cells round a patch, and under it, are refilled each substep with water that moves as the sea
  or river does there, and over the outermost tile the water is eased to that. A slow flow through the sides keeps the
  patch's volume that of the water it stands in for.
- **What sinks** out of the patch still feels the water's lift and drag, and is not simulated round any more.
- **The drawn surface** follows the simulated water through the last cells of a patch, then crosses under it, so no line
  shows where they meet.

## Taps, hoses and drains

Add > Taps and Drains puts one in the scene (`create_tap` for scripts and agents): a tap, a hose, a shower, a burst pipe, an
overflow that is always full, a drain, a pump. Each is a Water node set to "inflow" or "outflow", and it joins the
scene's water. Its outline and an arrow show in the viewport, never in a render; its handles move, size and turn it.

- **Shape.** Any: a box, a ball, a cylinder along its own Z, or a field model (Model names its node; an imported mesh is one).
  Simulate > Pour Water from Field and Drain Water Through Field do it for the selected field, and Fill Field with Water
  starts the shot with water in its shape (`water_from_model`). Grow shape by makes it bigger all round; Only its skin keeps
  to a layer a cell thick.
- **How much.** Litres a second is exact, to a particle. At 0, an inflow gives what its speed carries through the shape, and
  one with no speed is kept full; an outflow at 0 takes all the water that enters it.
- **How fast.** Speed is along the shape's own Z, Push out away from its surface, Velocity along the world's axes; they add up.
  Spread opens the stream into a cone. When litres and speed are both set, the stream of a box, ball or cylinder narrows to what the
  two ask for; a field model keeps its outline and gives drops.
- **Moving.** On, Litres a second, Speed, Push out, the corners and Rotation take keyframes. Ride on names a rigid or
  animated box to go with; Takes on its motion is how much of the shape's own motion its water gets (1: all).
- **Under water** a tap pushes the water round it away and a drain draws it in. In the open sea full water comes to a tap by
  itself.
- Fewest steps a frame helps a stream that is very fast or thin for its cells. A stream looks right from about 4 cells across.

`flip/taps.py` with the `ft_*` kernels works inside every substep: particles are born on the shape's skin where the flow points
outward, each at its own moment of the substep, so a fast or swinging hose leaves no gaps. A dead particle's place is used again,
so a fountain over a drain keeps its size. Rivers have springs and drains of their own (below) and can't share their water with
taps yet.

## Rivers and floods

**Water is a** on the Water node (or Add > River): a **spring** gives **Flow** cubic metres a second over a disc as
wide as its box, a **drain** takes it, **rain** falls over it (mm/h), and a **lake** fills the hollow it stands in up to its box's top
(only its box, where the ground holds no lake). Together they are one river, which runs over the ground, field parts and
boxes that stand still.

- **Method** (`src/orrunfx/flip/flood.py`, `simkit/shaders/flood.slang`): the shallow water equations on a height map
  that grows with the water: HLLC fluxes, slopes limited in space, Heun steps in time, hydrostatic reconstruction after
  Chen and Noelle 2017 (still water stays still over any ground, thin water runs down steep slopes), and Manning's
  friction (**Ground's roughness**). **River map cell** is its detail; 0 means four cells of the full water.
- **Full water** (above) takes over by itself where the surface is steeper than 0.4 (falls, bores) and round things.
- **Limits.** Things feel the map's water, and the map does not feel them or the full water: a log jam does not dam the
  river, and where a surge in the full water meets the calmer map a thin row of foam can form. Rigid bodies meet the
  ground plane, boxes and other rigid bodies, not terrain. The ground is read at the middle
  of each map cell, so a wall thinner than a cell can be missed. A flow thinner than a cell of the full water is held as
  water but not resolved. A river can't share its solver with other water, and its springs keep to the map.

## Look

The surface is Zhu and Bridson's particle surface built as bricks on the GPU (the MPM surface code), in two stores
per water: the water itself from its water particles only, with a wide, well-smoothed kernel (4 spacings, Yu-Turk
lambda 0.9, surface 1.2 spacings out so still water keeps its level within half a cell; MPM's 2 spacings left
grain-sized lumps on moving water: FLIP's surface particles are noisier than a solid's), and the spray (`<name>::spray`)
as small droplets 0.2 cells across, so a splash reads as mist, not marbles. Hiding a water hides its spray.
Lit shows it glossy blue-green; film renders (F12) trace it as water (IOR 1.333) with Beer-Lambert absorption at
pure water's measured coefficients (Pope and Fry 1997: 0.26, 0.057, 0.009 per metre at 610, 550, 450 nm): clear in a
glass, blue-green when deep. (The live Rendered view shows it opaque until its film preview takes over.)

## Against Blender

Checked 2026-12-23 against the manual's pages for the Ocean modifier and the liquid domain, flow and effector.

| Blender | Here |
| --- | --- |
| Ocean: depth, scale, smallest wave, choppiness, wind velocity, alignment, direction, damping, seed, fetch, sharpness | Sea depth, Wave height, Smallest wave, Choppiness, Ocean wind, Waves follow the wind, Wind direction, Waves against the wind, Seed, Wind's run, Peak sharpness |
| Ocean: spectrum | One, measured at sea (JONSWAP, TMA in shallow water). Established Ocean is Peak sharpness 1 with a long run. Turbulent Ocean (Phillips): **missing** |
| Ocean: foam coverage, spray map | Whitecaps; full water makes its own spray and foam |
| Ocean: repeat, spatial size, resolution | Sea drawn; nothing repeats visibly. Detail follows the eye, **no setting for it** |
| Ocean: time | Runs with the shot. **Missing:** a sea sped up, slowed or stopped by a key |
| Ocean: displace your own mesh, bake to images | **Missing** |
| Liquid: domain, resolution, border collisions | No domain: Cell size, and the grid follows the water |
| Liquid: CFL number, most and fewest steps | Cells a step, Most steps a frame, Fewest steps a frame |
| Liquid: time scale | **Missing** |
| Liquid: FLIP ratio, viscosity, surface tension | Splash, Thickness, Surface tension, Contact angle |
| Liquid flow: inflow, outflow, geometry | Water is a: inflow, outflow, body. Also a rate in litres a second, both ways |
| Liquid flow: any mesh as the source or the starting water | Box, ball, cylinder, or any field model (an imported mesh is one) |
| Liquid flow: use flow | On, with keyframes (held until the next key) |
| Liquid flow: initial velocity (source, normal, X Y Z) | Takes on its motion, Push out, Velocity; and Speed along its own axis, and Spread |
| Liquid flow: surface emission, is planar | Grow shape by, Only its skin |
| Liquid flow: sampling substeps | Not needed: water comes in at every substep, from where the shape is then |
| Liquid flow: a source painted by a texture or vertex group | **Missing** |
| Spray, foam, bubbles: on or off, speed limits, life, buoyancy, amounts | Foam, Foam starts at, Foam lasts, Bubbles rise, Most foam, Show spray, Show bubbles. **Missing:** separate amounts for wave crests and trapped air, bubble drag |
| Mesh: upres, particle radius, smoothing, concavity | Surface detail, Surface thickness, Surface smoothing |
| Guides: water steered by a moving object | **Missing** |
| Force fields on liquids | Force objects ([FORCES.md](FORCES.md)) act on full water. **Missing:** on the height map of a river and on the drawn sea |

## Gates

CI on lavapipe (`tests/flip`, simkit-tests workflow, about 8 minutes):

| Gate | Measure | Limit |
| --- | --- | --- |
| Still water | RMS speed after 2 s, hydrostatic pressure at mid depth, volume | < 1 % of sqrt(g h), 2 %, 1 % |
| Martin and Moyce 1952 | surge front, n^2 = 2 column (start delay up to T 0.3 for the gate lift) | 10 % |
| Floating crate | draft of a density-500 crate through the coupler | 5 % (2.5 % now) |
| No box | water off a 2 m ledge runs past 10 m; the grid leaves nothing behind | - |
| Far puddles | two puddles 1 km apart vs side by side: blocks and time | 5 %, 10 % |
| Sleep, resume | sleeps at rest, wakes when stirred; checkpoint resume bit-identical | exact |
| Honey spreading (Huppert 1982) | radius of a round heap | 15 % (2 % now) |
| Thick flow between walls | mean speed against Poiseuille's, walls on / between grid planes | 3 %, 15 % |
| Swinging drop | Rayleigh's period, 6 cells a radius | 10 % (8.6 % now) |
| Foam | made against the energy the water loses (Lamarre and Melville 1991): correlation, amount per joule between a 0.3 m and a 0.8 m dam; gone when calm | 0.93, 40 %, under 10 % of the peak |
| Ocean spectrum | a thousand buoys' records against JONSWAP / TMA, four bands of equal energy | 5 % |
| Ocean tank (before format 32) | a 10 m tank in 1 m waves for 3 s: level against the sea's, shape of its middle | 8 %, 5 % of the wave height |
| Open sea (P1-P5) | water before a crate lands and gone after it; a towed crate and one 1 km off; draft of a floating crate; level | see `tests/flip/test_open_water.py` |
| Patch edge (J1) | the drawn sea against the simulated surface over the last cells | 0.05 cells |
| Whitecaps (W1) | cover at 8, 12 and 20 m/s against Monahan and O'Muircheartaigh | a factor 1.5 |
| Flood | lake at rest over rough ground; dam breaks on wet and dry beds (Stoker, Ritter); Thacker's bowl; Manning's depth; volume | see `tests/flip/test_flood.py` |
| A lone drop at a floor's edge | its speed must not grow (it did, 1.7 times a step, and a river's frame never ended) | 0.1 m/s |
| River (R6) | flow through the full water at a fall against the river's; a crate floats and goes downstream | 15 % |
| Taps (T1, T2) | 5 L/s for a second: volume; speed of the stream; speed alone gives area times speed; a shape kept full | 1 %; 5 %; 5 %; 10 % |
| Any shape (T3) | volume of a turned box, cylinder and field model as starting water | 5 % |
| Drains (T4, T5) | litres taken at a set rate; a tap and a pump at the same rate; a jet under water raising the level | 1 %; 2 %; 5 % |
| Taps in motion (T6, T7) | shut until its key; where a box it rides on is; resume in mid pour | exact; 2 cm at 2 m/s; bit-identical |
| Thin stream | a tap over a dry floor: each ninth of the floor holds its part of the puddle | 35 % |
| Contact angle | half ball settling at 60 and 120 degrees, no gravity | 20 degrees |

The maximum particle speed never reaches 1 % of sqrt(g h) at rest: FLIP keeps a few cm/s of jitter in the top
layer, so the still-water gate is on the RMS speed.

4090 (`src/orrunfx/flip/gate_gpu.py`, slang-render target=obelisk gpu=4090): Lobovsky et al. 2014 wall pressures
(sensor 1 within 20 %), 1 M particles under 40 ms a substep, and the look shots. 

4080 (`src/orrunfx/coupling/together_gate_gpu.py`, slang-render target=moonhome app=true), 2026-12-22:

| Case | Measure | Result | Limit |
| --- | --- | --- | --- |
| Kleefsman 2005, dam break against a box, 18 mm cells (0.87 M particles) | water reaches the box | 0.024 s late | 0.03 s |
| | mean pressure at its foot (P1) while the water piles up, then runs back | 1.26 x, 1.13 x the measured | 0.75 to 1.25 |
| | the same 8 cm higher (P3) | 0.90 x, 1.02 x | 0.75 to 1.25 |
| Open sea, 16 m tank in 1 m waves for 20 s (1.4 M particles) | level against the sea's; shape of its middle | 5 cm; 6.5 cm | 8 cm |

P1 while the water piles up misses its limit by a hundredth, at both cell sizes tried (1.23 at 27.5 mm). In the
experiment P1 falls to P3's reading there, though it sits 8 cm lower; water at rest would read 0.15 rho g H more.
