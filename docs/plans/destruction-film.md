# Film-quality destruction (one PR)

Thread "Build film-quality destruction", 2026-12-22. Research with sources: Claude Doc "Film-quality destruction
research". Built on PR 628 (Slang rigid solver). The owner chose "Build all of it"; the closing check runs against this file.

## Goal
A wall, pane or plate that breaks in the app and in final renders the way film shots do: big pieces first, chosen
pieces breaking again where they are hit, metal that rips, thousands of real shards and a dust cloud, all of it in the
render.

## Found before code (2026-12-22, a real film render of a hit concrete wall)
- Confirmed: no debris and no dust in the picture (the sim held 100+ chunks), and broken faces in the outside's material.
- Also: the renderer looks a breakable's material up by its structural name, not its `look`, and never reads `interior`.
- One volume a scene in the renderer, so dust shares the gas domain's grid with smoke.

## Design
1. **Picture.** Broken faces are a mesh of their own (`<name>.inside`) with the material's `interior` look and fine relief
   made at render time from the rest position, so both sides of a crack match; concrete shows its stones, wood its rings,
   stone its layers. Chunks are drawn as shard shapes of the material, turned by their spin. Motion blur on all of it: a
   chunk moves by its velocity, a piece that broke in the shutter by its parent's motion.
2. **Shards and dust.** A crack throws shards per square metre of crack, spread over the facet. Shards are spheres to the
   solver, on the GPU: they hit pieces' real hulls (the bodies' BVH) and each other (a hash grid), one way. Dust from the
   same cracks goes into the gas solver as density and momentum. A scene without a gas domain gets one for its dust.
3. **Scale.** Over 512 shapes the pair search is a BVH built each substep, with the same sorted pairs as the full test.
4. **Breaking again, at the hit point.** One mechanism for "nested cuts" and "fracture at impact" (Müller et al. 2013's
   pattern fracture): when a contact loads a piece past what it holds (Hiramatsu and Oka: tension 0.9 F / d^2), the batch
   of substeps is undone, the piece is cut into cells centred on the hit, and the batch runs again with the new pieces
   glued to each other. So the hitter meets breaking pieces, not a solid that bounces it off. Room for new pieces is set
   aside at build: body numbers never change.
   A cut is kept as (piece, point, energy, seed); every reader (viewport, renders, caches, sound) makes the same pieces.
5. **Direction.** Weak and strong spots (point, radius, strength, density of pieces), `active_from` (held still until a
   frame), bonds that yield before they break, and rebar: bars as yielding bonds between the pieces they cross, drawn bent.
6. **Tearing metal.** After Pfaff et al. 2014, from the paper: where a sheet's plastic stretch nears `tear_strain`, its
   triangles are split; past it the sheet opens along the edge nearest to square with the pull.

7. **A fissure that runs along a path** (the owner, 2026-12-22: a character stomps and a crack runs through the ground
   towards a spot they choose, probably along a spline). Films steer the crack and simulate the rest: Double Negative
   drew curves over the Yellowstone runway of "2012" and peeled the ground open along them (CGW, Nov 2009); ILM's Jedha
   wave was animated clusters handed to the solver piece by piece (SIGGRAPH 2017); Houdini artists grow a mask along a
   curve that releases pieces (80.lv). So:
   - a `Fissure` on a ground breakable: path (points of a spline; the last is the target), width and depth along it,
     speed with ease in and out, jaggedness, side branches, lift of the edges;
   - it starts at a set frame, and the ground round its start cracks outward on that frame. The stomp is animated; no
     foot or force is simulated to set it off (the owner, 2026-12-22 18:21 UTC);
   - the ground is cut finely along the path and coarsely away from it. A front runs along the path: glue behind it
     lets go, pieces beside it are pushed apart and up, then left to the solver (never steered again), so edges
     crumble and fall in. Shards and dust come out of the same cracks as everywhere else;
   - ground away from the path stays held, so a large ground costs what its crack costs.

8. **Blender's settings** (Arc, 2026-12-23: nothing worse than Blender, small settings included). Bounciness, friction,
   damping, spin, starting asleep, solver steps, joint limits, motors, pass-through and on/off, in the solver, the
   scripts and the app. What Blender has and we do not is listed in `docs/DESTRUCTION.md`, "Next to Blender".

## Out of scope
Dust and shards pushing pieces back (their mass is under 1 % of the pieces'); tearing of sheets against themselves
(sheet-to-sheet contact); painting spots with the painter's brushes; guided sims; a USD schema for torn rebar.

## Old scenes
Every new setting on `Breakable` and `MetalSheet` defaults to off, so saved scenes run as saved and no format step is
needed. The Breakable node gets version 2 with shards and breaking again on. The dust cloud stays off by default (measured
on a CPU: 1 s a frame without it, over 12 s with it, because it is a gas simulation), and on for a slab the fissure makes.

## Acceptance (automated, lavapipe unless marked)
- **P1** a film render of a broken wall has shard pixels and inside-material pixels (Cryptomatte), and dust changes it.
- **P2** both sides of a crack match: relief on glued neighbours leaves no gap over 0.1 mm.
- **P3** motion blur: a moving shard and a piece that broke inside the shutter have motion; a still one has none.
- **D1** no shard's centre ends inside a piece, and shards at rest in a pile do not sink into each other (over 25 % of a radius).
- **D2** shards and dust gain no energy: with no gravity, total momentum of shards after emission does not grow.
- **D3** dust put into the gas equals dust given out by the cracks to 1 %, and none enters a piece.
- **S1** BVH pairs equal the full test's, bit for bit. **S2** (MoonHome) 20,000 pieces run; time and memory reported.
- **B1** cracks centre on the hit: new pieces' mean size grows with distance from it. **B2** the pieces carry the parent's
  speed: linear momentum to 1e-5, and no vertex moves over 0.1 mm at the cut. **B3** kinetic energy never grows at a cut.
  **B4** a resumed run equals a straight one, and time per cut is reported. **B5** a 20 m/s slug passes through a pane it
  used to bounce off.
- **C1** a yielding bond bends, then breaks; a rebar-held chunk hangs from its wall. **C2** a weak spot breaks first.
  **C3** a breakable is still until `active_from`.
- **F1** the front is where the speed curve puts it, to one piece, and nothing ahead of it has let go. **F2** the crack
  ends at the target. **F3** ground more than the set reach from the path does not move. **F4** nothing lets go
  before the start frame, and the ground round the start cracks on it. **F5** once let go, a piece gets no force but physics.
- **T1** a fast slug rips a hole through a plate and leaves with less speed; a slow one only dents it. **T2** area and mass
  are kept to 0.1 % by refining and splitting. **T3** with tearing off, results are bit-identical to before.
- **O1** files from every older format build and give the same pieces and bonds as before.
- **T4** (added 2026-12-23, from the owner's look at the clips) metal stands still within a few frames of the hit; a wall breaks out
  once: nothing is thrown from the hole later, and a 3 s run stays sound.
- **H1** (MoonHome) hero shot in the app: reinforced concrete wall, glass pane, steel plate; stills and a clip for the owner. **H2** a character stomps and a
  fissure runs along a bent path to a mark; a clip for the owner.
- A fresh-subagent check against this file, reported in the PR.
