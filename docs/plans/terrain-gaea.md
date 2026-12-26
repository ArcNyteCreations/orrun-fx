# Terrain as strong as Gaea

Arc, 2026-12-26: "We never made it as robust as tools like gaea", then, on the comparison and its plan: "Do it, and remember that
the way the tool works for a user in the ui is important". One pull request.

## Goal

Land that stands beside a photo of a real place, made and changed with the mouse in the app: rivers without a grid in them,
erosion that lays down as well as cuts, water, masks and colour that come from the land, real landforms, shaping by hand and
real places from survey files.

## Steps, and when each is done

1. **Land without a grid.** Water runs in any direction. *Done:* the slope directions of made land show no more four- or
   eight-fold bias than survey tiles do; no beads, 45 degree valleys or square patches in close-ups.
2. **Erosion that builds as well as cuts.** Fans, level valley floors, scree; uneven rain and rock hardness; all cores. *Done:* slopes
   and valley shapes lie within those of real places; a map first shows in about a second.
3. **Rivers, lakes, coasts.** Rivers that meander along a drawn line and keep their old bends; width, banks, bed; lakes; a sea
   level with beaches and cliffs; the water goes to our water. *Done:* the River plain and Sea cliffs presets read as a
   river and a coast.
4. **Masks and colour from the land.** Wear, deposit, flow, sun and soil as masks; ground painted by hand; colour from
   free aerial photos. *Done:* one mountain preset looks right with no hand work.
5. **Real landforms.** Mesas, canyons, islands and dunes with natural outlines and rock layers. *Done:* each preset has been
   put beside a real place.
6. **Shaping by hand.** Raise, lower, smooth and flatten brushes on the land; a drawn range, river or coast. *Done:* a valley
   can be painted where it is wanted.
7. **Real places.** USGS survey files (GeoTIFF) at true size, and a place loaded by its name on the globe (latitude and
   longitude). *Done:* a place loads in one step.

## On the screen (part of every step)

- Everything new is reached with the mouse in the Terrain bench; nothing needs a typed command or the graph.
- Work happens on the land itself: height and ground are painted, rivers, ranges and coasts drawn, points dragged.
- A change shows as a quick draft and then sharpens. Long work says how far it is and can be stopped.
- The common settings come first, in plain words and real units; the rest is tucked away.
- Picking a preset shows good land at once, whole, in the shot.
- Every action is one undo step.
- Pictures of the app itself for every step before the pull request is ready.

## Out of scope

Wind-blown sand as a simulation, drawn roads with their own surface, glaciers, settling snow, paging of huge worlds, engine
plugins, a learned model. Offered to Arc, not asked for.

## How

- **`native/orrunfx-core/src/erode.rs`**: one jittered point per cell, wandering ways down, implicit stream power, sediment that
  comes to rest on flatter ground, sliding slopes, beds of hard and soft rock, creep, lakes by a basin graph. It replaces the numpy
  macro solve (`macro.py`) and the patches of `detail.py`, which go.
- **`terrain/erosion.py`** runs it coarse to fine, a few steps at a time, so it can say how far it is, show a draft and stop.
  The land is solved with a margin round it, so its edge is ordinary land.
- **Water is a layer** of the land (`water`: its level), pointwise, so a river's bank is sharp at any cell. A Terrain Water node
  gives it as a surface with the ocean's material.
- **Shaping** is a stage like the others: strokes kept as strokes, worked out on a grid as fine as the brush needs.
- **Survey files** are read by our own small GeoTIFF reader; elevation comes from USGS 3DEP (public domain).
- No scene upgrades and no old-scene tests (Arc, 2026-12-26: nobody uses the tool before the release candidate). What is
  replaced goes in the same pull request.

## Blender

The full list of Blender's terrain settings and ours is `docs/TERRAIN_ROCK_PARITY.md`. This work closes: rain amount, variance and map;
deposition rate and capacity; the scour, deposit and avalanche outputs. It adds rows for sculpting height, rivers and importing
elevation data (Blender itself has no elevation import; its community add-on BlenderGIS does).
