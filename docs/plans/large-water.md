# Large-scale water (one PR)

Thread "Build large-scale water", 2026-12-22. Research and measurements: the Claude Doc "Large-scale water: research
and plan" and project files `orrun-fx/sims/large-water/`. Built on main after PR 628. This file is what the closing
check is run against.

## Goal
Seas and rivers as big as a shot needs, with nothing to size: the far water is cheap (a wave sum, or a height map), and
full simulated water appears by itself where something happens in it, follows it, and goes away when it is calm.

## Rule from the owner
No domain boxes for water. Nothing asks the user for a box: not the sea's patch, not the river's grid.

## Design
### 1. Patches of full water that place themselves (`flip/patches.py`, `flip.slang`)
- The simulated water is a set of square tiles (8 cells), switched on round things in or about to enter the water and
  off again a while after they left (first eased back to the water round them, so nothing pops). Tiles switched on are
  filled at once with water moving as the far water does.
- Each tile has its own floor: deep enough for the waves (2.25 significant wave heights) and for what floats in it. A
  thing that sinks past the deepest floor leaves the patch; still-water buoyancy and drag hold it from there.
- The far water is a source the tiles read: the wave sum (sea) or the height map (river). Same code for both.
- The level is held per patch, counted on tiles with nothing solid in them.
- Only files of the new scene format do this; older ones keep their box (`settings.open_water` off).
### 2. The join
The drawn sea follows the simulated surface through the overlap (height and slope), and dives under it only further in.
### 3. Whitecaps
Water accelerating down harder than a threshold breaks (Snyder and Kennedy 1983); foam stays where it was made and fades.
The threshold is set so that the covered share follows Monahan and O'Muircheartaigh 1980 (3.84e-6 U^3.41). A pure
function of time and seed: no state, so scrubbing and replay give the same foam. Drawn as rough white on the surface.
### 3b. Settings (added 2026-12-23)
Owner: nothing we make may be worse than Blender, settings included. Compared with Blender's manual; the settings that fit
what is built are in, the rest is listed as missing in docs/LIQUID.md "Against Blender".
### 4. Rivers and floods (`flip/flood.py`, `flood.slang`)
- Shallow water equations on a height map over the ground, second order (MUSCL, SSP-RK2, HLLC), with Chen and Noelle's
  2017 hydrostatic reconstruction. The research named Kurganov and Petrova 2007; that scheme does not keep a lake with a
  dry shore still, this one does, and it keeps depths positive.
- The ground: the terrain and other field models, still boxes and the ground plane, read once. Bridges are passed under.
- Objects: springs (m3/s), drains, rain (mm/h) and lakes filled to a level. Manning friction.
- The map grows by itself as the water spreads.
- Full water: round things in it, at drops and where the flow breaks, within a particle budget. One way: the height map
  feeds the full water, which does not push back into it.
### 5. Faster pressure
Profile first (MoonHome). A multigrid preconditioner for the conjugate gradients, used by new scenes.

## Out of scope
Narrow-band particles; waves going from full water back into the height map; waves that curl over in the drawn sea; a river running
into the sea; sediment.

## Acceptance
Lavapipe unless marked. "Existing gates" are tests/flip and tests/coupling as they were.
- **P1** A sea with nothing in it simulates no particles. A crate dropped in gets water before it touches; taken away, the
  tiles go within a few seconds. Two crates 200 m apart cost what two patches cost, not the sea between them.
- **P2** A box towed at 5 m/s for 30 m stays in simulated water all the way; no particle is missing.
- **P3** A patch in waves keeps the sea's level within 8 % of the wave height and its shape within 5 % (as the old tank).
- **P4** A crate of density 500 floats with half its volume under in open sea without waves, within 5 %.
- **P5** Resume is bit-identical over a frame where tiles changed; old scenes give bit-identical results to main.
- **J1** Across the join, the drawn heights differ by under 0.05 cells and the slopes by under 3 degrees; and no outline
  in a film render of the shot that showed it.
- **W1** Whitecap cover within a factor 1.5 of the law at 8, 12 and 20 m/s, over times not used to set it. Same foam when a
  time is asked for twice or in another order.
- **R1** A lake with dry shores and islands on rough ground: speeds under 1e-4 m/s after 60 s.
- **R2** Dam break on a dry bed against Ritter: L1 depth error under 2 % of the dam's depth at 200 cells.
- **R3** Thacker's planar slosh in a bowl for 3 periods: L1 error under 5 % of the depth at the middle.
- **R4** Volume: springs + rain - drains - outflow equals what is stored to 1e-4.
- **R5** A published flood case with measured or agreed data, if it can be fetched. (It could not: the one found, the
  Environment Agency's test 5 in Zenodo 5047565, holds other solvers' results without the ground they ran on.)
- **R6** A river over a step gets full water at the drop by itself; a crate in it floats downstream; the flow through the
  patch is within 15 % of the river's.
- **M1** The multigrid solve gives the same result as the old one to the solver's tolerance, in at most half the rounds
  on the deep tank (8 m wide, 5 m deep, 12.5 cm cells: 166 rounds before), and growth with depth is less than half as steep.
- **M2** (MoonHome) a 50 m patch at 25 cm cells: time a frame, against the old solver. Goal at least 1.5x faster overall.
  **Missed for the solve alone** (run 51313364294, RTX 4080, 2.9 M particles): 65.8 ms a frame with the grids, 68.8 with
  the old solve, although it takes 16 rounds instead of 57: a round costs more, and much of the frame is on the CPU. With
  the old water code (the sea's tables and solve as they were) the same frame took 408 ms, but the card ran at a lower
  clock then, so the true gain is somewhat smaller. An earlier run (51271214913) had 75.0 against 69.8.
- **S1** (MoonHome) film shots: crate in open sea, far sea with whitecaps, river over a fall with a crate.
- Fresh check against this file; result in the PR.
