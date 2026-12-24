# Rocks, cliffs and textured ground (one PR)

Arc 2026-12-23: two Blender add-ons (Lithos Terrain, LITHI) do things we can't. Asked why our terrain has no textures or
displacement, and whether hero shots get ground with real depth without a simulation. This plan answers yes to that.

## Goal

1. **Rocks:** a generator for boulders, slabs, spires, arches, outcrops, stacks, columns and cliffs, with rock types that
   crack, layer and weather in their own way, and presets.
2. **Ground:** terrain (and rocks) drawn with real surface textures, in the viewport and in renders. Near the camera the
   texture's height is **real geometry in the bricks**: it has silhouettes, casts shadows and meets things that touch it.
3. **Terrain:** more presets; terrain scatters the rocks and turns its steep slopes into real cliffs with ledges and overhangs.

## Why the first terrain plan missed this

It treated the job as shape only, checked against elevation data. No check looked at a finished terrain up close. Here
close-up pictures are part of acceptance, and Arc sees them before the merge.

## Methods picked

| Part | Pick | From |
|---|---|---|
| Rock body | Fragments cut by joint sets plus random cuts; proportions 2 : sqrt 2 : 1 | Domokos et al. 2020 (rock fragments average 6.63 faces, 8.93 corners, n = 556); Fujiwara et al. 1977 |
| Blocks in cliffs and outcrops | The rock is cut by joint planes; blocks near the surface stay, shrink or fall out, each a rounded implicit block | Paris et al. 2020, *Modeling Rocky Scenery using Implicit Blocks* (idea; the paper could not be opened, no code used) |
| Layers | Beds of uneven thickness and hardness; soft beds cut back further | differential erosion, as Paris et al. 2019 |
| Broken-surface roughness | Self-affine noise, Hurst exponent 0.8 (granite, basalt), 0.46 (sandstone) | Ponson et al. 2007 and the work it cites |
| Rounding | Edges and corners wear first (spheroidal weathering), as a rounded blend of the block faces | Beardall et al. 2007 (idea) |
| Repeat-free textures | Hex tiling, no histogram step | Mikkelsen 2022 (JCGT, MIT), reimplemented |
| Texture data | CC0 photo scans from Poly Haven: colour, normal, roughness, height | listed in components.toml |

GPL add-ons: ideas only, no code or assets.

## Design

- **Surface weights in the bricks.** A voxel channel `ground` (8 x u8, 4 samples a brick side) holds how much of each of six
  layers lies at a place, plus a tint and a wetness. Terrain and rocks use the same channel; each store names its palette.
- **Shading** (`slang/ground.slang`): the hit reads the weights, samples the layers' textures on the three axes with hex tiling,
  and blends them by height, so sand lies between stones and does not fade over them. Every place that reads a field's colour,
  roughness and normal gets it, so the moving Rendered view, the still view and final renders agree. Programs for scenes
  without such a store do not contain the code.
- **Displacement is geometry.** The builder adds the same textures' height to the distance before it is sampled into bricks. The
  shader's normal map only adds what is finer than a brick cell, so nothing counts twice.
- **Rings.** A terrain model is an assembly: the finest bricks (down to 1 cm) round a hero point, then rings of twice the cell
  and twice the width. Neighbours blend to the same height at the seam. About 10,000 bricks a ring, whatever the size.
- **Cliffs** apply the rock blocks to the terrain's own distance where it is steep, so they are the terrain, not props on it.
- **Scatter** places rock models as instances: each variant is stored once.
- **Solid view** shows one coarse store of the same terrain, in clay like every other field (only Rendered draws materials).

## Cost of real displacement

The renderer already traces bricks, so finer ground costs memory and build time, not a new method: about 1 KB a brick. A
continuous displacement of the whole landscape at 1 cm would not fit; rings make the detail follow the hero point.
Below the finest cell the depth is a normal map only.

## Detail that follows the camera (Arc, 2026-12-23 06:11 UTC)

"Couldnt we have a node to the camera to keep the detailed ground following the camera?" Yes: a **Follow Camera** node gives the
terrain model the camera's path instead of one hero point.

- **A shot with a keyed camera:** each ring is every place within its distance of the *path*, not of a point. It is built once for
  the shot, so the ground does not change while the camera moves and cannot pop.
- **A long move** past the brick budget is built in stretches of the path. Neighbouring stretches overlap, bricks sit on one fixed
  world grid, and height is a function of world position, so the bricks both stretches hold are identical. The change
  happens where the ring that differs is farther than its detail can be seen.
- **Flying freely in the viewport:** there is no path to read ahead. The rings move to the camera after it stops, rebuilt off
  the window's thread. The time this takes is measured and written here.

## Out of scope

Grass blades and plants, water surfaces (PR 649), simulated soil, rebuilding the ground during a free viewport move, game export with
five detail levels (rocks export through Field to Mesh), matching new presets to elevation data.

## Acceptance

1. **Fragments:** bare boulders over 60 seeds average 6 to 7.5 faces and 8 to 10.5 corners, axis ratios within 15 % of 2 : sqrt 2 : 1.
2. **Roughness:** the measured Hurst exponent of each rock type's surface is within 0.1 of its value.
3. **Rock types differ:** for each pair of types, block shape, layering or roughness differs by a stated, measured margin.
4. **Rocks are sound:** every preset is one closed solid with no floating crumbs over 1 % of its volume, and a distance whose
   slope stays under the bound the store states.
5. **Same textures on both sides:** the shader and the builder agree on colour, roughness and height within 2/255 at 1,000 points.
6. **Displacement is real:** at grazing view the ground's outline and its shadow change when displacement is turned on; brick
   heights match base + texture height within half a cell; a small sphere resting on the ground touches the raised stones.
7. **No seams:** along ring borders the two rings' heights agree within half a coarse cell; no see-through pixels.
8. **Same picture for old scenes:** a scene without ground gives the same bytes as main.
9. **Viewport:** Rendered moving, Rendered still and final render show the ground's colour within 5 % of each other on average.
10. **Terrain:** at least 20 presets, each builds and gives finite heights; scatter puts rocks on the ground (their lowest point is
    under it, their centre is not) and cliffs only where the slope says so.
11. **Old files:** scenes with the first To Field Model node build what they built before.
12. **Speed:** a boulder in 10 s, a 512 m terrain with 2 cm hero ground in 90 s on 4 cores.
13. **Look:** real-app close-ups (ground at eye height, ground at 30 cm, boulder, cliff, wide view) shown to Arc before the merge.
14. **Follow Camera:** along a keyed path the ground under every frame's camera has the finest cell; two overlapping stretches hold
    byte-identical bricks where both are finest; in a moving-camera clip no frame-to-frame change of the ground's height
    exceeds what the camera's own motion explains (static geometry: zero change).
15. **Fresh check** of the branch against this list.

## As built

- **Settings:** [TERRAIN_ROCK_PARITY.md](../TERRAIN_ROCK_PARITY.md) lists Blender's settings for displacement, terrain and rocks beside ours,
  with the gaps by name (vector displacement maps, displacing along other axes, whole planets, rivers that lay down sediment).
- **Measured** (4 CPU cores, no GPU): bare boulders 6.53 faces and 9.07 corners on average; surface roughness within 0.03 of
  each rock's Hurst exponent on fine lags; a 256 m terrain with 2 cm ground 29 s, 12 to 20 s after the view moved; a 512 m
  granite mountain with cliffs and 3 cm ground 60 s. In the app on MoonHome (run 51418629620) the 2 cm ground took 62 to
  75 s to catch up after a stop in free flight, much longer than the build alone here: that is the number to expect.
- **Repaired after the first app pictures:** cliffs tore along closed cracks (a neighbouring block that reaches past its crack
  was skipped), stood behind fins at their foot (a hollow may not go lower than the ground before it now) and kept thin
  wedges. Terrain Strata has *Uneven*: hard layers stand as walls, soft ones as slopes, so a canyon is no wedding cake.
- **Speed work:** tiles whose place in the rings did not change are reused, terrain samples are read once for all rings and levels,
  and ravines (`phasor_sums`) and cliffs (`cliff_cut`) are compiled. All give the bricks they gave before.
- **Added after the first pictures:** scattered rocks sink to where they are broad, boulders are turned to lie on their underside,
  and *Bare patches* lets soil and stones through grass and sand.
- **Repaired after the second app pictures** (run 51344829706): dark slits where a coarse ring's last cell lay millimetres over the fine
  ground (its rim goes under now); hollows in cliffs had saw-toothed lips and stretched stones, and single blocks hung in the air;
  the canyon was smooth from far away (bigger blocks, *Rock bands*); grass, soil and stones met along smooth lines.
- **The live view and ten thousand stones:** the low desert shot lost the graphics card. The view learned the light on every brick side of
  every stone (about ten million places, 32 times over) in one go, and Windows resets a card that is busy for over 2 s. It now
  takes at most a million places at a time.
- **Arc's look at the third pictures:** boulders too smooth, and set down instead of grown in. The scattered ones were built with 3 cm
  cells, which hold no chips; boulders and slabs now have finer cells, rougher faces and deeper textures by default, and Terrain
  presets place them at full detail. Granite and gneiss cliffs have rougher faces too. *Dirt round rocks* (terrain/banks.py) raises an uneven lip of earth and stones round each.
- **Arc on the granite cliff:** "still bland, the rock is too smooth". The blocks cut from cliffs never got the textures' depth, only soft noise,
  and a 1.5 m texture has no cracks to show 60 m away. *Cliff detail* lays scans of whole cliff faces over bare rock, as shape on the cut blocks too
  (`Sheet.clad`), and `ground_heights` is compiled: the test cliff builds in 28 s with it (22 s without; 40 s before the kernel).
- **The slope at a cliff's foot** looked flat and bare. *Stones under cliffs* (terrain/stones.py) banks up gravel there and lays loose copies of
  the rock models on it. Stones shaped from the ground's own height were tried first: they read as humps. The test cliff gets about 5,000
  pieces from 0.3 m up; placing them takes 4 s.
- **Studio floor:** a light preset's grey floor cut through terrain that crosses height zero; a shot with terrain has none now.
- **Solid view:** the plan first said it would be coloured by layers. It is not: no field shows its materials there.
- **What the fresh check found** (acceptance 15): no broken feature. Tests were missing for the outline, shadows and contact of displaced
  stones, for rays between rings, for the shader's height and for the moving view; they are there now. Line 5 holds for 99 % of the points:
  the rest lie where the shader's texture filter rounds. Line 1 is about bare fragments (*Corner cuts* 0.65); the node starts
  at 1.8, a more worn boulder. Line 2 measures the broken-surface function, before layers and wear. Piles are loose stones, so the
  crumb rule doesn't count for them.
- **Long moves:** the whole way is built at once until *Brick limit* says no; then *Build in stretches of* is set by hand. *Overlap*
  (60 m) keeps the place where the ground changes that far from the camera.
- **Old scenes** (acceptance 8): a 48-pixel field scene without ground gives the same bytes as main in the path-traced view and in film.
