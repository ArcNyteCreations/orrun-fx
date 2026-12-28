# Terrain

Orrastra's terrain generator builds landscapes from kilometres down to a metre: a mountain range eroded by rivers,
the gravel fans at their mouths, its lakes and coast, and the snow, grass and rock on top. It is the **Terrain** page of
the app, nodes in the graph (category **Terrain**), and `terrain_*` commands in code mode. The result is a field model on
bricks, drawn and rendered directly; polygons only when you export.

Plans and gates: `docs/plans/terrain.md`, `docs/plans/terrain-gaea.md` (this engine and the page) and `docs/plans/rocks-and-ground.md` (materials, fine ground, cliffs). Rocks:
[ROCKS.md](ROCKS.md). Blender's settings beside ours: [TERRAIN_ROCK_PARITY.md](TERRAIN_ROCK_PARITY.md). Research behind the choices: project files `orrun-fx/terrain/`.

## Using it

Open **Terrain** (WORLD > Terrain). The land fills the shot. The card at its top right shows it from above (**PLAN**), as a
section (**SIDE**), by **HEIGHT** and by where water runs (**FLOW**); you can draw on the card as well as on the land.

**Start.** Pick a picture: 28 landforms (mountains, canyons, deserts, coasts, volcanoes, the Moon and more). The whole land shows as
a quick look first and then sharpens. The bar says how far it is; **Cancel** stops it and keeps the quick look. *Get this place* takes a
latitude and longitude in the United States and how wide a piece you want, and loads it at its true size; *Open a survey file* takes a
GeoTIFF of your own. Another landform takes the first one's place and keeps what you shaped and painted by hand.

**Shape the land.** Take a tool and drag on the land itself:

| Tool | What it does |
|---|---|
| Raise, Lower | As many metres as *Strength* says. Ground lowered beside a river or a lake fills up to it |
| Smooth, Flatten | Evens out bumps; pulls the ground level |
| River | Click points from the spring to the mouth, double-click to end. It winds by itself, with a deep side and a gravel bar at every bend, old bends beside it, banks and water. It wears its own valley through hills, follows the valleys of a real place, and ends in the sea or in the river it meets |
| Range, Valley | A line of mountains, or a valley. They lie *under* the erosion, so rivers wear them into shape. *Strength* is how high or deep they come out after that wear, as far as the rock can stand it: peaks that are as steep as they can be stay lower. A valley under the water beside it fills up |
| Coast | The shore along your line; the sea lies on one side of it |
| Grass, Dirt, Sand, Scree, Rock, Snow | Paints that ground |

*Size*, *Strength* and *Soft* set the brush; **[** and **]** change its size and **Esc** puts it away. A drawn line's points can be dragged
later. Every stroke is one undo step.

**Settings.** The parts the land is made of, in order, each with its most used settings; **All** shows the rest in the Lens. **Add** puts
in another part: sea, rivers, erosion, ravines, rock layers, cliffs, a pattern, a snow line, colours, or water.

**Build** makes the ground finer: how much of the land, how fine, and *Fine ground* (1 cm at the finest) round the camera, where the
stones of the photo-scanned surfaces are real shapes. *Follow the camera* keeps it along the camera's whole move; *Also where you
fly* adds the place where you stop the view. *Export* writes EXR heights and OBJ or USD meshes with weights and scatter instances.

**Nodes.** Picking a landform lays it out as nodes, so every part can be changed. A terrain wire (triangle socket, green) carries a
*recipe*; nothing heavy runs until something samples it, and every costly step is kept by its content, so a change late in the
chain never works the land out again.

| Node | What it does |
|---|---|
| Terrain Land | Starts a land: where and how fast it rises, how old it is, its rock (softness, hard and soft beds, their tilt), its rain (uneven, a dry lee side), gravel, valley floors, slides, creep and lakes |
| Terrain Erosion | The same wear on whatever land comes in: a real place, a height picture, your own strokes |
| Terrain Real Place | A survey file, or a place by latitude and longitude. Its rivers and lakes are found |
| Terrain Sculpt | The strokes of Raise, Lower, Smooth and Flatten. They stay when the land under them changes |
| Terrain River | A drawn river, or banks and water for the rivers the erosion made. Drawn through hills, it also gets a Terrain Spline under it, so that the erosion wears its valley |
| Terrain Sea | Sea level, with cliffs where waves cut headlands back and beaches in the bays; along a drawn shore if you like |
| Terrain Water | The surface of lakes, rivers and sea, for a water material |
| Terrain Colour | The colours of a real landscape, by what lies where, measured from public domain aerial photos |
| Terrain Preset | A finished landscape to start from (see above), any seed |
| Terrain Shape | A volcano, crater, mesa, field of mesas, plateau, island or hill with a natural or round outline: stamped, pinned (hard rock that erosion leaves standing) or as extra uplift. *Seed* changes the outline |
| Terrain Spline | A range to raise, a valley for water to follow, or a level road bed. *Heights* are what a valley's floor is kept under and a range's crest is pushed up to while the land wears; *Hard rock* keeps a range standing where softer land wears down |
| Terrain Mask | Where something applies: by altitude, slope, flow, curvature, what was worn away or laid down, sun, distance to water, noise, painted strokes or an image |
| Terrain Amplify | Ravines and gullies running downhill (phasor noise), sized by wavelength |
| Terrain Terrace | Rock layers and terraces on steep ground; *Uneven* gives each its own thickness and hardness |
| Terrain Noise | 21 patterns (fractals, ridges, dunes, ripples, craters, cracks, terraces, slickrock...) from 9 base noises, mixed in 10 ways |
| Terrain Image | A height picture, placed, turned, repeated, blurred and mixed in |
| Terrain Cliffs | Turns steep ground into real cliffs: blocks between cracks, ledges, overhangs, fallen blocks, by rock type |
| Terrain Climate | Snow line and rain shadow from a prevailing wind |
| Terrain Auto Material | Rock, scree, dirt, grass, sand and snow weights by slope, height, flow and climate |
| Terrain Snow | Real snow where a map says: fresh, wind-packed or old, with depth, an edge, filled hollows and bare steep rock (see Snow and materials by hand) |
| Terrain Cover | Rock, scree, dirt, grass or sand where a map says, over what Auto Material chose |
| Terrain Scatter | Places rocks (wire Rock or Rock Preset nodes in) or marks places for anything else, a pure function of world position |
| Follow Camera | Keeps the finest ground along the shot camera's way (wire it into the field model's Focus) |
| Terrain to Field Model | Bakes a region into bricks with its materials, fine ground near the camera, cliffs and scattered rocks |

Features (shapes, splines, masks) wire into the Land or Preset node's *features* input; a mask also wires into a
stage's *mask* input to limit it.

**Snow and materials by hand.** Snow painted from the page is one of these. Pick *Snow* or a ground material under *Paint* on the Terrain page, then
drag round where it should lie, on the map card or in the shot (Land mode, **A**); with *Erase* on it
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
terrain_start(preset="alpine")                       # or place="36.10, -112.10", wide=8000; or path="survey.tif"
terrain_draw("raise", [[0, 0], [400, 100]], size=300, strength=120)
terrain_draw("river", [[-2000, 1500], [0, 200], [2500, -900]], size=40)
terrain_add("sea", {"level": 0.0})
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

**One world, sampled anywhere.** A land is solved once for its whole square and kept by content. Everything finer (ravines, strata,
patterns, materials, scatter) is a pure function of world position, using our own fixed-polynomial maths (`terrain/fmath.py`) and
integer hashing, so any tile, at any time, in any order, gets the same bits: neighbours agree exactly on their shared edge.

**Erosion** (`native/orrunfx-core/src/erode.rs`, run by `terrain/erosion.py`). Land rises and rivers cut it by the stream power law
`dh/dt = U - K A^m S`, solved implicitly down the drainage tree (Braun and Willett 2013).

- *No grid in it.* Each cell holds one point at a random place inside it, and water picks its way down among the neighbours by
  slope and chance. Slope directions show no more four- or eight-fold bias than survey tiles do (measured inside the land).
- *It lays down as well as cuts.* What rivers carry comes to rest where the ground is too flat to move it: fans at the mouths of
  valleys, level floors, lake deltas. Slopes over their angle slide and leave scree; hilltops creep round.
- *One land at every detail.* The sharp land starts from the first look itself, on the same samples, and finer levels only add their
  own gullies: 3% of the years each. On slopes, what counts is the water that drains through a strip as wide as a first look's cell, and
  soil creep is solved for the whole step, so finer cells don't make the land steeper (`tests/terrain/test_real_places.py`).
- *Rock and rain.* Beds of hard and soft rock, tilted or level, make benches and rims; hardness and rain vary from place to place.
- *Lakes* fill to their lowest pass through a basin graph.
- It runs coarse to fine, on all cores (one river tree beside another). A coarse draft shows in about a second; the sharp land takes
  about ten on four cores. It says how far it is and can stop between steps.
- It is solved with a margin round it, so the edge of the land is ordinary land.

What it leaves behind (drainage, wear, deposit, soil, lakes, the river network) feeds masks, materials and *Terrain River*.

**Rivers** swing by the curvature law of Howard and Knutson (1984): a bend grows where the current leans on its outer bank, until
its neck is cut through and leaves an old bend. **The sea** reaches everything below its level that the land's edge lets it reach.

**Ravines** are phasor noise (Tricard et al. 2019; Grenier et al. 2024 for terrain), reimplemented from the papers: kernels oriented
across the downslope direction, a ravine-shaped profile, a compact window so it is local and seamless. Ravines finer than twice the
sampling step are left out.

**Bricks.** `terrain_build` and To Field Model turn the height into an ordinary SDF, `z - h`
scaled by the steepest slope so it never overshoots and cut off at the tile's sides and floor,
in a brick store, plus two voxel channels: splat weights (6 materials, u8) and flow (log area, u8). About 1 KB per
surface brick. The viewport traces these bricks directly at any size (a terrain tile is its own view store).

**Materials and climate.** Snow above a snow line lowered on north faces and in the wind's lee; rain shadow from
upwind ridges; rock above the rock slope, scree where slides came to rest,
dirt in channels, sand on flats near water, grass elsewhere where rain allows. Weights always sum to one.

**Checked against real places.** Every landform of the Earth has been put beside survey heights of a real place of its kind
(`scripts/terrain/preset_sheet.py`). `tests/terrain/real_places.json` holds what the survey says of the 26 places (how high, how steep, how
much is level) and a test holds the landforms to it. The survey has no Moon or Mars, so those two are made by eye. `terrain/metrics.py` also
measures drainage, river concavity and grid bias. **Colours** come from the aerial photos in the US Geological Survey's US Topo maps (public domain), measured
by `scripts/terrain/palettes.py` into `terrain/palettes.json`; no photo is in the repo.

**Real places** are fetched from the US Geological Survey's 3D Elevation Program (public domain, about 10 m between samples) and kept
on your computer, so a scene opens again without a network.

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
too steep to hold it. With no rocks wired in there is only the gravel.

**Bare patches and rock bands.** *Bare patches* lets soil and stones through grass and sand; where two materials meet they run
into each other in tufts and crumbs. *Rock bands* lays lighter and darker beds through bare sandstone, limestone and slate, which
is what a canyon's walls show from far away. Other rocks have none.

**Cliff detail.** A rock texture two metres wide cannot show how a whole cliff breaks. *Cliff detail* lays scans of whole cliff
faces (6 to 12 m a tile) over bare rock and cut cliffs: their cracks and broken blocks are real depth wherever the cells are fine
enough, and their light and dark shade the rock's own colour. Granite, basalt and marble break in blocks; sandstone, limestone,
slate and tuff in beds. *Cliff detail size* scales the cracks.

**Follow Camera** reads the shot camera's whole move ahead (the camera nodes in use and their cuts, or the render settings' own camera; *Last frame* says how far, 0 = to its last key or cut) and builds the fine ground along it once, so nothing changes while
the shot plays. *Build in stretches of* splits a very long move: only that part of the way is held at a time, and bricks two
stretches share are identical, and *Overlap* keeps the place where the ground changes that many metres from the camera. In free flight there is no way to read ahead: with *Also where you fly* the ground catches up
after the view stops. It is a rebuild and not instant: 60 to 75 s at 2 cm on an RTX 4080 machine.

**Cliffs** work on the terrain's own distance: where it is steep the rock is cut by its cracks into blocks, and blocks near the
face stay, sink back or are gone. They are part of the ground and meet it without a join.

## Limits and next stages

- A world is one square: as big as its cells times their size. Paging a whole world as the camera moves is later work.
- Real places by latitude and longitude cover the United States; elsewhere, open a GeoTIFF.
- Fine ground costs memory: about 1 KB a brick, 10,000 or so bricks a ring. *Brick limit* stops a build that would not fit.
- Not in it: wind-blown sand as a simulation, roads with their own surface, glaciers, snow that settles, a learned model.
- The Solid shading mode shows the tile and its scattered rocks in clay, at the far cell, without the fine ground. Rendered, final renders, the map card and exports show the materials.
- Plants and scattered things (docs/PLANTS.md) stand on the built ground, its bumps and the dirt round its rocks included, when
  they are wired to the node's *Terrain* output. *Grow* and the Library do that for you.

## Licences

All code here is our own. Reimplemented from papers: stream power (Braun and Willett 2013), phasor
noise (Tricard 2019, Grenier 2024; public code is AGPL and was not used), meandering rivers (Howard and Knutson 1984). GPL terrain tools (richdem, TopoToolbox,
Blender ANT) were not used. Elevation: U.S. Geological Survey, public domain.
Aerial colours: the photos in the U.S. Geological Survey's US Topo maps (most taken by the USDA's NAIP), public domain; only the
measured numbers are in the repo.
