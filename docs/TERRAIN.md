# Terrain

Orrun FX's terrain generator builds landscapes from kilometres down to a metre: a mountain range eroded by rivers,
the ravines in its slopes, the scree under its cliffs, and the snow, grass and rock on top. It lives in the node
graph (category **Terrain**), on the **Terrain** board of the Stage, and in code mode (`terrain_*` commands). The
result is a field model on bricks, drawn and rendered directly; polygons only when you export.

Plans and gates: `docs/plans/terrain.md` and `docs/plans/rocks-and-ground.md` (materials, fine ground, cliffs). Rocks:
[ROCKS.md](ROCKS.md). Blender's settings beside ours: [TERRAIN_ROCK_PARITY.md](TERRAIN_ROCK_PARITY.md). Research behind the choices: project files `orrun-fx/terrain/`.

## Using it

**On the Terrain board** (rail: WORLD > Terrain). The shot stays big; the map card at its top right shows the
terrain from above (**PLAN**: materials lit by the sun, water, contour lines), in **SIDE** view (its silhouette and
the section through the middle), by **HEIGHT** (a fixed colour ramp from the lowest to the highest point) and by
**FLOW** (where water runs: brighter is more upstream area). The bottom frame holds the terrain Graph and, beside
the Lens, the **Build** panel:

- *Start from preset* adds a Terrain Preset node, one of 28: mountains, canyons, deserts, coasts, volcanoes, the Moon,
  Mars, a forest floor and more. They are in the Library too, with pictures.
- *Tile size* and *Far detail* choose how much terrain becomes bricks round the origin and how fine (a 512 m tile
  at 2 m builds in seconds; 1 m shows every ravine and takes longer).
- *Fine ground* builds the ground down to a chosen cell (1 cm at the finest) where the camera is, so the stones and ripples of
  the photo-scanned surfaces are real shapes there. *Follow the camera* keeps it along the camera's whole move; *Also where
  you fly* adds the place where you stop the view.
- *Build* bakes that tile into a field model (a Terrain To Field Model node, shown in the shot). One undo step.
- *Export* writes the tile as EXR heights and OBJ / USD meshes with splat weights and scatter instances.

The map pictures are made on a worker thread, so editing a node never holds the window; the map updates when the
new terrain is ready.

**Nodes.** A terrain wire (triangle socket, green) carries a terrain *recipe*; nothing heavy runs until something
samples it, and every expensive step is cached by content, so changing a late stage never re-solves the early ones.

| Node | What it does |
|---|---|
| Terrain Macro | Starts a world (seed, grid size, cell) and erodes it: uplift, rivers cutting down (stream power), lakes filling to their spill point, hillslopes creeping and scree settling at the talus angle |
| Terrain Preset | A finished landscape to start from (see above), any seed |
| Terrain Shape | A volcano, crater, mesa, plateau, island or hill: stamped, pinned (erosion keeps it) or as extra uplift |
| Terrain Spline | A ridge, river or road through points: ridges rise, rivers carve a graded valley erosion keeps, roads flatten a bench |
| Terrain Mask | Where something applies: by altitude, slope, flow, curvature, noise, painted strokes or an image; steers uplift, erodibility or a stage's strength |
| Terrain Detail Erode | Close-up erosion on a fine grid (default 3.75 m), seamless across tiles |
| Terrain Amplify | Ravines and gullies running downhill (phasor noise), sized by wavelength |
| Terrain Strata | Rock layers and terraces on steep ground; *Uneven* gives each its own thickness and hardness |
| Terrain Noise | 21 patterns (fractals, ridges, dunes, ripples, craters, cracks, terraces, slickrock...) from 9 base noises, mixed in 10 ways |
| Terrain Image | A height picture, placed, turned, repeated, blurred and mixed in |
| Terrain Cliffs | Turns steep ground into real cliffs: blocks between cracks, ledges, overhangs, fallen blocks, by rock type |
| Terrain Climate | Snow line and rain shadow from a prevailing wind |
| Terrain Auto Material | Rock, scree, dirt, grass, sand and snow weights by slope, height, flow and climate |
| Terrain Snow | Real snow where a map says: fresh, wind-packed or old, with depth, an edge, filled hollows and bare steep rock (see Snow and materials by hand) |
| Terrain Cover | Rock, scree, dirt, grass or sand where a map says, over what Auto Material chose |
| Terrain Scatter | Places rocks (wire Rock or Rock Preset nodes in) or marks places for anything else, a pure function of world position |
| Follow Camera | Keeps the finest ground along the shot camera's way (wire it into the field model's Focus) |
| Terrain To Field Model | Bakes a region into bricks with its materials, fine ground near the camera, cliffs and scattered rocks |

Features (shapes, splines, masks) wire into the Macro or Preset node's *features* input; a mask also wires into a
stage's *mask* input to limit it.

**Snow and materials by hand.** In the Build panel, *Lay on land* and pick old, wind-packed or fresh snow, or a ground material. The
Lasso is then in your hand: drag round where it should lie, on the map card or in the shot (Land mode, **A**); with *Erase* on it
cuts a piece out. Lines, spots and the brush work on it too, and so do outlines traced from a photo. *Move* picks a drawn area to move it, change
its strength or give its edge a fade in metres. What lies there is set on the Terrain Snow or Terrain Cover node:

- *Depth*, *Edge width* (how far in from the outline it reaches full depth) and *Uneven depth* (drifts).
- *Levels over* and *Fill hollows*: snow covers a smoothed copy of the ground, so it is deep in hollows, thin on humps, and tall stones
  stand out of it. *Holds to*: steeper ground sheds it.
- *Surface relief*: soft swells on fresh snow, ridges along *Wind towards* on wind-packed snow, hollows melted by the sun on old snow
  (*Sun hollows* is their width). *Dirt*: dust and small stones on it.

The snow is part of the ground, not a colour on it: it is built with the ground's finest cells near the camera, so it has an edge,
casts shadows and hides what is under it. Plants stay rooted in the ground below. A map *filled from the land* can't cover the same land; use a Terrain
Mask (altitude, slope, flow) in the node's *mask* input for that, alone or together with a map.

**Code mode.**

```python
snow = terrain_lay("snow", settings={"type": "old", "depth": 1.5})        # a map and a Terrain Snow node after the shown terrain
land_draw(snow["name"], {"kind": "area", "rings": [[[0, 0], [30, 5], [22, 25], [-4, 18]]]})
info = terrain_info(stats=True)            # which terrain the scene shows, its size, stages, slope/relief numbers
terrain_preview("map.png", layer="flow")   # the map card's picture as a PNG (plan, height or flow)
terrain_build(size=512, cell=1.0)          # bake a tile into a field model and show it (one undo step)
terrain_build(size=512, cell=2.0, fine=0.02, follow_camera=True)   # 2 cm ground along the shot camera's move
terrain_export("tiles/", size=2048, step=1.0, tile=512, formats=["exr", "usd"])
```

Exported tiles are `tile + 1` samples a side, so neighbours share their edge samples exactly (no cracks when
displaced side by side); `overlap` adds samples beyond that. EXR and PNG rows run north first. Each tile has a
metadata JSON (origin, step, min/max height for displacement bounds, seed, content key) and `terrain_tiles.json` lists them.

## How it works

**One world, sampled anywhere.** A terrain is a seed plus a fixed macro grid (default 256 x 256 cells of 30 m,
centred on the origin). The macro layer is solved once for the whole world and cached by content key. Everything
finer (detail erosion, ravines, strata, noise, materials, scatter) is a pure function of world position, using
our own fixed-polynomial maths (`terrain/fmath.py`) and integer hashing, so any tile, at any time, in any order,
gets the same bits: two neighbouring tiles agree exactly on their shared edge (the seam gate checks `==`).

**Macro erosion.** Uplift (optionally varied by features and masks) against river incision by the stream power
law `dh/dt = U - K A^m |grad h|` (n = 1, m = 0.4), solved implicitly along the drainage tree (Braun and Willett
2013) on coarse-to-fine levels. Flow is D8; depressions are routed through a basin graph with a priority flood
(Barnes et al. 2014 idea) so water leaves every closed basin over its lowest pass, and the path from the pass to the
pit is carved so outlets incise. Real lakes (deeper than 1 m, at least 4 cells) fill to their spill level and show
as water. Hillslope diffusion acts off the channels (so river profiles keep their concavity), and thermal erosion
settles slopes steeper than a varied talus angle into scree.

**Close-up detail** runs on world-aligned overlapping patches (48 cells plus an 8-cell halo) blended by a partition
of unity. Each patch erodes its own fine grid with the coarse parent's drainage area as a floor, so small gullies
know the big river they feed (the coarse-parent-plus-halo idea from Schott et al. 2024, reimplemented). Ravines are
phasor noise (Tricard et al. 2019; Grenier et al. 2024 for terrain), reimplemented from the papers: kernels oriented
across the downslope direction, a ravine-shaped profile, a compact window so it is local and seamless. A level of
detail rule skips detail and ravines finer than twice the sampling step.

**Bricks.** `terrain_build` and To Field Model turn the height into an ordinary SDF, `z - h`
scaled by the steepest slope so it never overshoots and cut off at the tile's sides and floor,
in a brick store, plus two voxel channels: splat weights (6 materials, u8) and flow (log area, u8). About 1 KB per
surface brick. The viewport traces these bricks directly at any size (a terrain tile is its own view store).

**Materials and climate.** Snow above a snow line lowered on north faces and in the wind's lee; rain shadow from
upwind ridges on the macro grid; rock above the rock slope, scree under cliffs where thermal erosion dropped debris,
dirt in channels, sand on flats near water, grass elsewhere where rain allows. Weights always sum to one.

**Presets are checked against real terrain.** `scripts/terrain/dem_stats.py` measured real elevation tiles (AWS
Terrain Tiles; Bernese Alps, Colorado Rockies, Appalachians, Grand Canyon) into `tests/terrain/dem_stats.json`:
median and 90th percentile slope, relief, hypsometric integral, drainage density and river concavity. The gates
hold the Alpine and Rolling hills presets inside bands round those numbers, and check that erosion moves a terrain
toward them. The DEM data is not shipped or fetched at run time.

**Surface materials.** Each brick store carries a `ground` channel: how much of each of six layers lies at a voxel, a tint and
a wetness. The renderer reads it and draws photo-scanned surfaces (CC0, Poly Haven; the *Ground textures* component) with
hex tiling, which hides the repeat, on three axes so cliffs are not smeared. Layers blend by height: sand fills the gaps
between stones instead of fading over them. Without the component the layers show simple made-up surfaces in the same colours.

**Real depth.** The builder adds the same textures' height to the ground before it goes into bricks. Near the camera the
stones therefore have outlines, cast shadows and touch what stands on them. The renderer adds a bump only for what is finer
than a cell, so nothing counts twice. *Texture depth* 0 gives bump alone, *Bump strength* 0 gives shape alone.

**Rings.** Bricks are finest near the hero point or the camera's way; each ring outward has twice the cell. Neighbouring rings
blend to one height at their border, and the coarser one's rim tucks under the finer ground, so a low camera sees no gap.

**Dirt round rocks.** Earth and small stones pile up against the foot of every scattered rock, uneven all round and higher on its
uphill side, so it looks grown in and not set down. *Dirt round rocks* sets how high (0: none). It is part of the fine ground, so
rocks far from the camera, where the cells are too big for it, have none.

**Stones under cliffs.** What breaks off a wall gathers at its foot. *Stones under cliffs* banks up gravel there and lays loose
copies of the rocks wired into *Rocks* on it, the largest farthest out (0: none). Nothing lies on the walls themselves or on ground
too steep to hold it. With no rocks wired in there is only the gravel. Scenes from before this setting open with it at 0.

**Bare patches and rock bands.** *Bare patches* lets soil and stones through grass and sand; where two materials meet they run
into each other in tufts and crumbs. *Rock bands* lays lighter and darker beds through bare sandstone, limestone and slate, which
is what a canyon's walls show from far away. Other rocks have none.

**Cliff detail.** A rock texture two metres wide cannot show how a whole cliff breaks. *Cliff detail* lays scans of whole cliff
faces (6 to 12 m a tile) over bare rock and cut cliffs: their cracks and broken blocks are real depth wherever the cells are fine
enough, and their light and dark shade the rock's own colour. Granite, basalt and marble break in blocks; sandstone, limestone,
slate and tuff in beds. *Cliff detail size* scales the cracks. Scenes saved before it open with 0, so they look as they did.

**Follow Camera** reads the shot camera's whole move ahead (the camera nodes in use and their cuts, or the render settings' own camera; *Last frame* says how far, 0 = to its last key or cut) and builds the fine ground along it once, so nothing changes while
the shot plays. *Build in stretches of* splits a very long move: only that part of the way is held at a time, and bricks two
stretches share are identical, and *Overlap* keeps the place where the ground changes that many metres from the camera. In free flight there is no way to read ahead: with *Also where you fly* the ground catches up
after the view stops. It is a rebuild and not instant: 60 to 75 s at 2 cm on an RTX 4080 machine.

**Cliffs** work on the terrain's own distance: where it is steep the rock is cut by its cracks into blocks, and blocks near the
face stay, sink back or are gone. They are part of the ground and meet it without a join.

## Limits and next stages

- One macro grid per world: a world is as big as its grid times its cell (7.7 km at 256 x 30 m; 2048 x 30 m is
  61 km). Paging a whole world into bricks as the camera moves is renderer work for later; Build makes one tile.
- Fine ground costs memory: about 1 KB a brick, 10,000 or so bricks a ring. *Brick limit* stops a build that would not fit.
- Not yet: meandering rivers, braids, deltas, coasts (T4); sims carving terrain (T5); a learned terrain prior (T6).
- Only Alpine and Rolling hills are matched to elevation data; the other presets are made by eye.
- The Solid shading mode shows the tile and its scattered rocks in clay, at the far cell, without the fine ground. Rendered, final renders, the map card and exports show the materials.
- Plants and scattered things (docs/PLANTS.md) stand on the built ground, its bumps and the dirt round its rocks included, when
  they are wired to the node's *Terrain* output. *Grow* and the Library do that for you.
- Files made before the fine ground keep the first Terrain To Field Model and look as they did. *Upgrade* on the node moves
  it to the new one.

## Licences

All code here is our own. Reimplemented from papers: stream power (Braun and Willett 2013), priority flood (Barnes et
al. 2014), multi-scale erosion amplification (Schott et al. 2024; their code is MIT and was read, not copied), phasor
noise (Tricard 2019, Grenier 2024; public code is AGPL and was not used). GPL terrain tools (richdem, TopoToolbox,
Blender ANT) were not used. Elevation statistics were measured from AWS Terrain Tiles (Mapzen terrarium; sources
include SRTM, GMTED, NED and others, see the AWS registry entry); only the summary numbers are in the repo.
