# Painted snow, poured materials, shaped smoke, drawn cracks (one PR)

Arc 2026-12-25: "how would we place snow by hand that looked like real snow not a texture ... I would want as Exact as possible."
Build 3 of the Houdini gap overview: any shape, any painted area. The snow is first: the Glacier lake (Cracker Lake) needs it.

## Goal

1. **Snow on land.** Paint, draw or trace an area; real snow lies there, with thickness, an edge, and a snow surface.
2. **Ground materials.** The same areas can be rock, scree, dirt, grass or sand.
3. **Pouring.** Sand, snow and mud start from any model and can keep pouring, with their own friction.
4. **Smoke.** Smoke and fire start from any model; explosions have a direction and trails.
5. **Breaking.** Cracks follow a drawn line; a hit starts sparks, dust or an explosion (not a splash: water makes its own where a thing falls in).
6. **Tearing.** Cloth rips under a pull and is cut by a blade (added 2026-12-25, from Arc's note on the overview: combat scenes).

## One form for a painted area

My Map (`usermaps.py`), saved with the scene: brush, line, spot, fill and, new, `area`: closed outlines with holes, the edge
in metres. The photo tools write `area` marks; everything here reads a map and does not care who made it.

## Snow

- **Shape.** A `snow` stage on the terrain, laid by the ground's builder on every ring like the dirt round rocks, so it is
  as fine as the ground: 2 cm by the camera. Snow lies on a smoothed copy of the ground: deep in hollows, thin on humps, stones
  poke through where it is thin. It thins to an edge over a set width, and does not stay on slopes steeper than a set angle.
- **Surface.** Three kinds, from field descriptions: *fresh* (soft swells), *wind-packed* (sastrugi: ridges along the wind),
  *old* (summer snow: suncups, bowls 0.2 to 0.8 m wide with sharp rims down the slope, dust on the rims).
- **Light.** Each kind has a thick layer's own white for its grain size and dust (numbers from Warren 1982 and Kokhanovsky and
  Zege 2004, kept as constants). Light goes in and comes out centimetres away, so fine grain is not shaded by its own slope: the
  surface's shading is blurred by that spread (`look/ground.py _made_snow`). Up close a few crystals mirror the sun
  (`gd_crystals`). Not done: light that crosses a shadow's edge or glows through a thin rim (true scattering paths).
- **No photo texture.** The free snow scan the ground used has footprints in it, and shows as a repeated picture.

## Out of scope

Snow sliding off terrain as a simulation of the whole mountain, snow on cliffs' ledges, avalanches,
milky lake water and the lake's own import (photo tools, lake thread).

## Acceptance

1. **Areas:** an `area` mark agrees with a plain point-in-outline test; soft edge exact in metres; 40,000 points stay fast.
2. **Thickness is real:** in the middle of a painted patch the built surface stands the set depth over the bare ground (within
   10 % on flat ground); outside it the ground is unchanged to the bit.
3. **Edge:** the snow thins to nothing within the edge width of the outline, with no step over one cell at its rim.
4. **Hollows and humps:** snow is deeper in hollows than on humps, and none lies on slopes 10 degrees over the angle it holds to
   (slopes of the land without what *Levels over* evens out: snow lies over a steep bump narrower than that).
5. **Seams:** tiles, rings and regions agree as they do without snow.
6. **Old scenes:** a terrain without snow builds the same bricks; ground pictures without snow layers do not change.
7. **Look, numbers:** diffuse albedo in the visible for each kind within the measured range (fresh 0.85 to 0.95, wind-packed 0.75 to 0.88,
   old 0.5 to 0.75), blue at least as bright as red in clean snow; snow in the shade is bluer than snow in the sun.
8. **Look, eyes:** app renders from 2 m, 30 m and 500 m beside the lake photo and free snow photos. Arc sees them.
9. **Material areas:** the painted material's weight is the strength painted; weights still sum to one.
10. **Pouring:** any closed model fills with the right volume within 5 %; a steady pour of q kg/s adds q within 5 %; two bodies with different
    friction rest at different angles; a stop and resume gives the same grains.
11. **Smoke:** smoke starts inside a model's own shape and moves with it; a directed blast sends most of its momentum within its cone; trails
    leave smoke along their paths.
12. **Cracks:** with a drawn line, pieces' borders follow it within one small piece's size; without one the pieces are as before.
13. **Hits:** an effect starts on the frame and at the place of the hit, only when the hit is hard enough; replay gives the same.
14. **Tearing:** a blade cuts a hanging sheet in two and the cut half falls; a pull rips only past the fabric's own limit, square to
    the pull; going back and playing again gives the same rip; caches keep it.
15. **Blender:** its settings for each area listed beside ours, gaps named.
16. **Fresh check** of the branch against this list.
