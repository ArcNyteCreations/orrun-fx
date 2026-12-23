# Force objects: wind, vortex and magnet

Arc, 2026-12-23: "Do 1 and 3 and 4 as well", "1 pr each". Item 3 of the list: force objects (wind, vortex, magnet).
Particle zones already have force nodes; the solvers have none, only three separate wind settings (Gas Domain, Hair
Object, Weather). This adds one kind of object, placed in the scene, that every simulation near it feels.

## Methods picked

- **Wind and vortex are moving air**, not a push: each sim feels them through its own drag law, so a feather flies and
  a brick stays. (Blender's and Houdini's wind fields do the same with a "wind factor" / "air resistance"; a plain
  acceleration field moves heavy and light things alike.) Everywhere outside a force's reach nothing changes.
- **Wind**: everywhere, a beam (fan: keeps its momentum as it spreads, so speed falls as 1/width) or a ball. Gusts are
  a divergence-free sum of waves carried along by the wind (Taylor's frozen turbulence).
- **Vortex**: Burgers-Rott swirl (solid core, 1/r outside, peak at the radius) with the inflow and updraft profiles of
  Baker's vortex, which a comparison with measured tornado-like vortices found best near the ground
  (Gillmeier et al., University of Birmingham).
- **Magnet**: a bar with two poles; the pull on iron is M grad|B|, M = 3B/mu0 for a soft-iron sphere, saturating at
  1.71 MA/m (Froehlich-Kennelly). Per kilogram, so shape and size do not matter. The rigid-body magnet papers
  ("Magnetic Rigid Bodies", CGF 2024) also let magnetised bodies act on each other; here only the magnet acts.

## Scope

1. Scene object `ForceObject` (`scene.forces`), node **Force** and **Force Solver**, format migration, validation.
2. One evaluator in numpy and one in Slang reading the same records (`coupling/forces.py`, `forces.slang`).
3. Who feels it: rigid bodies and breakable pieces, cloth (unified and VBD), hair, sand / snow / mud, water (spray in
   the air; "stir" turns the body of water), smoke and fire, particle zones (node **Feel Forces**). Switches per force.
4. It can ride on a rigid or animated box, and its numbers can be keyframed while the sim runs.
5. App: Add menu (Wind, Fan, Whirlwind, Whirlpool, Magnet), outliner group, properties, drawn in the viewport, moved with
   the usual tools; palette, code mode, Library, docs/FORCES.md.

6. Added 2026-12-23, after Arc's "anything we make cant be WORSE than Blender", settings included: the types push, turbulence,
   drag, spring and bend; falloff by sphere, tube and cone; noise in world space; weights per object; moves and turns; slip.
   The comparison with Blender's list, and what is still missing, is in docs/FORCES.md.

Out of scope: magnets acting on each other or on cloth hardware, forces on falling rain and snow, on characters' flesh, on
metal sheets, on the old SPH fluid and on destruction dust; waves raised by wind (Ocean wind does that); ZOZO and NeDO cloth (auto picks another
solver, a pinned one says so).

## Gates

| # | Gate | Pass |
|---|---|---|
| 1 | numpy and Slang evaluators agree | 1e-4 of the peak |
| 2 | A scene whose forces are off, or that no simulation in it feels | same result as without them, bit for bit |
| 3 | Vortex: peak swirl at its radius, equal to its speed; gusts' divergence | 1 %; 1e-3 |
| 4 | Box in a steady wind against the exact speed of quadratic drag | 3 % |
| 5 | Magnet's pull against the far-field dipole-pair formula; lifts iron where pull > weight, leaves wood | 2 % |
| 6 | Hanging cloth in wind leans as drag against weight says | 10 % |
| 7 | Loose sand reaches the wind's speed less its terminal lag; the inside of a heap does not move in a 3 m/s wind | 10 %; < 1 mm |
| 8 | Whirlpool turns the water; the water keeps its volume | right way round; 2 % |
| 9 | Smoke follows a fan | 15 % of its speed in the beam |
| 10 | Twice the handovers | results within 5 % |
| 11 | Resume from a checkpoint | bit for bit |
| 12 | Create, move, keyframe, undo, delete in the app and in code mode; UI monkey presses the new actions | no error |
| 13 | Push direction for each thing it acts from; falloff, side, tube and cone against their formulas | 1e-6 |
| 14 | Spring swings as cos(wt) and settles at its rest length; drag follows its two laws | 8 %, 1 cm; 5 % |
| 15 | Bend makes a circle of radius speed / rate | 3 cm of 0.5 m |
| 16 | Weights 0.5, 0, -1, 2 on boxes; a push of twice gravity lifts cloth, sand, water and hair, and at half weight carries them | 5 %; 20 % of the fall |
| 17 | Moves and turns off; slip 1 lets wind along a sheet pass | no turn, no travel; 5 % |
| 18 | A push moves smoke | faster than 0.2 m/s in 10 frames |
