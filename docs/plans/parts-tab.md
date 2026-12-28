# Building by parts: the Parts workspace

Arc, 2026-12-27: hard surfaces made the way real ones are, "holes in it that the bolts go through", as "a separate tab
almost like CAD but faster". The mockup was approved the same day ("I love the mockup", "Go ahead with the plan").
One pull request.

## What is built

1. **Parts and links** (`src/orrunfx/assembly/`). One **Field Parts** node takes a hull and holds panels, bolts, ribs
   and hinges as data. Every part is closed and has a thickness. A panel is the skin between the hull and the hull
   moved in by the thickness, cut by one plane per outline edge, each set back by half the gap, so two panels that
   share an edge share its plane. A bolt drills every part its shank goes through. Nothing is drilled by hand.
   Each part is baked on its own; a bolt is baked once and placed.
2. **The workspace**, after Layout's modeling tools: Panel P, Split K, Bolt F, Rib R, Hinge H, Fit check C, Pull off T,
   Select S, X deletes. Typed sizes, undo, a ruler, pull-apart and X-ray.
3. **Fit check.** The measured gap of each pair, bolts that hold nothing, thin panels under a countersink, bolts near an
   edge, panels nothing holds, and each hinge swung through its whole range. Each finding offers its fix.
4. **Simulation gets facts, not physics** (Arc, 2026-12-27: "Remember not to overbuild things that simulations should be
   doing"). Parts hands over each panel's middle surface, thickness and material, which parts each bolt joins and how
   strong it is, and each hinge's axis and limits. The metal, joint and Rig solvers do all bending, tearing, breaking
   and moving. Pull off (T) only hides a panel to look behind it.
5. **Clean-up.** The bolt, rivet and hole plugs go, with their tests. Vent, panel and handle plugs stay.

Blender's settings for the same work, added on the way: Solidify's offset side, bevel by angle and corners only, inset
outwards, 15 degree snapping while splitting, Mirror by a plane or an object and flip side, Array over part of a ring
and by set spacing, snapping to edge centre and perpendicular with a step of one's own, a ruler between any two points
with angles, and real bolt sizes with depth, countersink, counterbore and clearance.

Out of scope: visible threads, sketch constraints, STEP export, hinges on curved edges (the tool says no and why).

## Gates

| # | Gate | Pass |
|---|---|---|
| 1 | Gap between neighbours, measured across the seam on a curved hull | within 0.1 mm of the set gap |
| 2 | Moving a bolt | its holes move in every part it joins; undo restores the recipe exactly |
| 3 | Fit check | finds every planted mistake, none on a clean assembly |
| 4 | Hatch | swings its full range without touching |
| 5 | The view follows a drag | within 100 ms (on the 4090 PC) |
| 6 | One panel changed, 2 mm cells | rebuilt within 1 s, no other part baked again |
| 7 | Hand-over to the solvers | thickness, material, bolt places and strengths, hinge axis and limits match the model; no solver code in Parts |
| 8 | Everything by mouse alone, and by script | both, same scene |
| 9 | Memory, whole pod side at 1 mm cells | under 100 MB on the graphics card; a second bolt adds no bricks |

The test piece is one side of Arc's pod with an opening hatch. The pod's files are read only and stay out of this repo;
the tests here use a cylinder hull and a box hull.

## Shared ground

Corner storage where cuts meet a face, and drawing while clicking: the knife thread's change. Gray look, boxed groups and
sliders: the interface thread's. Format and command API numbers are taken last.
