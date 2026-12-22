# Sims: weather (clouds, rain, snow, wet ground), one PR

Thread "Sims: weather", 2026-12-21. Item 3 of the owner-approved sims plan (project files `orrun-fx/sims/seamless/`
PLAN.md, research-F-weather.md). Built on PR 595 (gas without a box). User doc: `docs/WEATHER.md`.

## Goal
1. **W0 moist air.** Water vapour, cloud water and the heat of condensation on the sparse gas grid, in air whose
   density falls with height, so a warm moist bubble rises, forms a cloud at the right height and tops out where it
   should.
2. **W1 rain and snow.** Cloud water turns into rain or snow (by temperature), falls, evaporates below the cloud and
   lands on the ground, with every kilogram of water accounted for.
3. **W2 look.** Clouds drawn as volumes (bright, sharp-edged, lit through many bounces) in the viewport and in film
   renders and exported as VDB; rain as falling drops and snow as flakes near the camera, haze further off.
4. **W3 ground.** Rain wets the ground (darker, shinier, puddles in the hollows); snow piles up on what it can reach,
   not under shelter, slides off steep slopes and drifts behind obstacles; both respond to terrain and models.

## Method (reimplemented from papers; no code copied)
- State as **differences from a still, layered sky** (the sounding): theta', q_v', q_c', q_p. A sleeping tile is
  undisturbed air, so the sparse grid's culling stays right (research F worried that culling by condensate is wrong:
  tiles sleep on every difference, vapour and heat included).
- Anelastic air (Lipps and Hemler 1982): div(rho0 u) = 0. Solved with the gas's multigrid CG in the variable
  sqrt(rho0) p, which keeps every off-diagonal -1 and only changes the diagonal.
- Saturation adjustment by Newton steps (water and ice blended by temperature); Kessler (1969) autoconversion,
  collection and evaporation; one precipitation field, rain or snow by temperature, falling at a fixed 10 and 2 m/s
  (Thunderscapes, arXiv 2412.00703; the plan's decision).
- Soundings: Weisman and Klemp 1982 (storm), BOMEX (Siebesma et al. 2003, fair-weather cumulus), a stratus layer
  and a winter one with slow large-scale lift (steady rain, snowfall).
- Near-camera drops and flakes are a pure function of time (no state): drop sizes from Marshall and Palmer 1948,
  speeds from Atlas et al. 1973. Far rain is haze with the extinction the same drops give.
- Snow cover: exposure to the falling direction (Fearing 2000), angle of repose, lee deposition; degree-day melt.

## Decisions
- Own solver name (`weather`), own scene objects and own shader (`weather.slang`, which includes gas.slang). The gas
  solver only gains an additive hook for the pressure matrix's diagonal: gas results stay bit-identical.
- The boxed-gas note in the plan is out of date: weather uses the open grid; the ground and a lid are walls.
- Terrain is on main, so the ground is any field model or terrain seen from above, else a flat plane.
- Weather time may run faster than the shot (`time_scale`); drops near the camera always fall in shot time.

## Out of scope
Lightning, tornado and hurricane presets, wet cloth, rain filling liquid sims, snow handed to MPM (W4 hand-off to W6);
Coriolis, radiation, separate ice and graupel species; two-way coupling with smoke and fire domains (thread "Sims: make
sims work together").

## Acceptance (automated; CPU or lavapipe unless marked GPU)
- **A1 sounding**: hydrostatic to 1e-4; the storm sounding's CAPE inside 1500-3000 J/kg (counted without the weight
  of the condensed water, as Weisman and Klemp do); cloud base (LCL) known.
- **A2 dry bubble** (Bryan and Fritsch 2002, 20 x 10 km): w max at 1000 s within 15 % of 14.54 m/s, theta' max within
  10 % of 2.07 K. *Measured (104 m cells): w 13.08 (-10 %, pass); theta' 1.75 (-15 %, MISSED). At 52 m on the RTX 4080: w 14.34 (-1 %), theta' 1.90 (-8 %), pass. The carrying scheme never
  makes new extremes, so it cannot pass the 2.0 K it starts with, and the thin warm cap loses a further 12 %. Kept,
  because water must never go negative; the GPU run at 52 m shows how it closes.*
- **A3 moist bubble** (same paper, saturated air): w max within 15 % of 15.71 m/s. 208 m cells in the nightly test have a
  20 % band; 104 m cells on the GPU use this one. *Measured (RTX 4080): 14.07 at 104 m (-10 %), 15.39 at 52 m
  (-2 %), pass.*
- **A4 constant density**: the anelastic solve equals the gas solver's when rho0 is constant (bitwise matrix, field
  difference under 1e-5 relative); weighted divergence after projection under the solver tolerance.
- **A5 water budget**: vapour + cloud + rain in the air + rain on the ground constant to 1e-4 relative while nothing
  crosses the sides (all six closed is refused: that pressure problem has no unique answer).
- **A6 cloud base** of a surface-heated cumulus within one cell or 10 % of the LCL; w never above sqrt(2 CAPE).
- **A7 rain**: a falling rain layer reaches the ground when the fall speed says; rain above 2 C, snow below 0 C;
  evaporating rain cools the air under the cloud.
- **A8 terrain**: moist wind over a ridge makes cloud, more rain on the windward half than the lee half (a broad ridge and
  rain that forms in minutes; over a narrow one real rain spills past the top too).
- **A9 repeat**: two runs bit-identical; resume from a checkpoint equals a straight run.
- **B1 cloud look** (CPU): viewport and film agree on a test cloud's mean brightness within 10 % (optical depth 20 and 60,
  sun from four sides; *a thin cloud, depth 5, lit from the camera's side is up to a quarter bright in the viewport*); a
  thick cloud's sunlit side (depth 200) at least 0.7 of a white Lambert card's; detail refinement keeps each voxel's cloud water within 2 %.
- **B2 drops**: count and mass flux of the drawn drops give the asked rain rate within 5 %; same frame, same drops.
- **C1 wet ground**: dry-to-wet albedo and roughness follow water depth; puddles stand only in hollows, level to 1 mm.
- **C2 snow cover**: snow mass equals what fell to 1 % (in wind: with what hit the sides of obstacles); none under a roof; slopes above the repose angle shed it.
- **S1 scene**: new format version with a migration; an old file still opens; a saved weather scene round-trips.
- **GPU (MoonHome, one batched run)**: A2 and A3 at 100 m, a 10 km storm's frame time, look shots.
  *Measured (RTX 4080, run 50982264287, beac0bc): a storm at 200 m cells is 30 minutes old after 342 s and then takes 0.9 s
  a step (3,484 tiles); at 100 m cells 5.9 s a frame of 2 steps (20,341 tiles). About half of a step is the shared pressure
  solve waiting on the card. Lit frames 40 ms (storm), 74 ms (fair clouds); final render of the storm 248 s at 256 samples.*
- Real-app shots shown to the owner before merge. Fresh-subagent check against this file, result in the PR.

## Owner's look, round 1 (2026-12-22)
Snow and clouds approved. Changed: rain is drawn as clear streaks with splashes and rings in puddles (real motion blur left
it invisible); puddles on a flat floor are part of the wet floor instead of a plate of water with a rim; `darkness` for
storm clouds (viewport within 20 % of a path-traced reference). `darkness` and `streaks` are looks, not physics.

## Owner's look, round 2 (2026-12-22)
Rain approved ("as good as the snow"). The storm "is one solid cloud that looks a little like smoke": researched and rebuilt.
What it lacked against real storms (Stull ch. 14; Thunderscapes; Gayet et al. 2012): a cluster instead of one tower (now
`trigger_count` 7), time and room for a flat ice top (40 min, 40 km), a wide flat underside, ice that looks unlike water
(bigger crystals, soft streaks instead of billows), and rain (packed ice now falls as soft hail). A 500 m trial: ice top 966
km2 and 13 mm of rain after 40 min, against 123 km2 and 1 mm at 20 min for the old preset.
MoonHome run 51016839399 (2e467d7, 300 m voxels, 3,504 tiles): 40 minutes of storm in 280 s, film shot 68 to 165 s. After it, the
triggers moved upwind (`DRIFT`): the rain's middle after 40 min went from 11 km downwind to 0.2 km along the wind (500 m trial).

## The whole sky (owner, 2026-12-22 09:47 UTC)
"A real storm covers the sky. Instead of making the whole storm a simulation, add a tray of pre-animated clouds that we cover
the sky with that don't eat the simulation budget, then use simulations like this one above the scene together [with] lightning,
snow, rain." Films do it this way: ILM's Twisters combined a library of simulated cloud shapes and sky pieces round the hero
storm (befores & afters, 2025-05-16); Pixar's Lightyear wrapped a repeating cloud texture as a shell with thickness
(PlanetAndClouds paper). Scope: covers (`weather/cover.py`), lightning (`weather/lightning.py`), both renderers, one command.
The Library panel that will list the covers is another thread's.

Gates:
1. A patch joins up with itself: the step over the seam is no larger than steps inside (test_cover).
2. The sky to 80 km costs one patch: at 150 m voxels at most 5,500 leaves held for 28,000 or more drawn; the simulation is not
   touched; making a new moment takes under 2 s on 4 cores at 150 m.
3. The whole of the simulated storm is kept, wherever its top spreads; with `cover_gap` 1 the cover 2 km from it thins to
   under 35 % (test_cover).
4. A cover and its billows ride the wind (two voxels in the time two voxels take) and change on the way.
5. Lightning: the asked rate within 4 sigma, a third to the ground, any frame first; viewport glow within 20 % of film at optical
   depth 20 and 60 (test_cloud_look).
6. The owner likes real-app shots: storm sky with the simulated storm, a yard under the storm sky, every cover.
