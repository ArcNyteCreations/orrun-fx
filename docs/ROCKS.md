# Rocks

Boulders, slabs, pebbles, spires, stacks, arches, outcrops, cliffs, basalt columns and rubble piles, as solid field models: they
break, collide, take paint, moss and snow, and join other fields with booleans. Polygons only on export (Field to Mesh).

Plan and checks: `docs/plans/rocks-and-ground.md`. Blender's settings beside ours: [TERRAIN_ROCK_PARITY.md](TERRAIN_ROCK_PARITY.md).

## Using it

- **Library > Rocks:** 54 presets. A click puts a **Rock Preset** node in the scene. *Seed* gives another rock of the same sort,
  *Scale* its size, *Detail* how fine it is built.
- **Rock** node: everything adjustable. *Shape* and *Rock type* choose the form and how it behaves; the rest changes one thing
  at a time (cracks, layers, roughness, weathering, moss, lichen, snow, colour).
- **Many rocks:** *Number of rocks* over 1 gives a group, spread out and sized by the settings below it. *Different rocks* is
  how many shapes are made; each is stored once however often it appears.
- **On terrain:** wire rocks into **Terrain Scatter** (they sit in the ground, upright or along the slope), and add **Terrain
  Cliffs** for rock faces that are part of the terrain. See [TERRAIN.md](TERRAIN.md).

```python
library_place("rock:granite_boulder")
create_node("rock", "r", params={"form": "arch", "kind": "sandstone", "size": [6, 2, 4], "seed": 3})
```

## Rock types

| Type | What sets it apart |
|---|---|
| Granite | Big, few-sided blocks with rounded corners; coarse grain |
| Basalt | Dark, sharp and dense; cliffs and stacks stand in columns |
| Sandstone | Level beds, soft ones worn back into ledges and hollows |
| Limestone | Pale regular beds, open cracks and rain-cut pits |
| Slate | Splits into thin flat sheets with ragged edges |
| Marble | Pale and massive, with folded grey veins |
| Gneiss | Hard, with wavy light and dark bands |
| Volcanic tuff | Soft, crumbly and full of holes; wears into rounded towers |

## How it works

A boulder is a fragment: a block cut by flat faces until it has the faces, corners and proportions measured on real broken rock
(Domokos et al. 2020: 6.63 faces and 8.93 corners on average; sides about 2 : 1.41 : 1) at *Corner cuts* 0.65. The node starts at 1.8, a boulder that has lain about and
lost more of its corners (about 7.6 faces and 11 corners). Outcrops, stacks and cliffs are cut by
their rock type's sets of cracks into blocks, and blocks near the surface stay, shrink or fall out. Layers have their own
hardness, and soft ones weather back further. Edges wear before faces.

The broken surface is self-affine noise with the roughness exponent measured for that rock (Ponson et al. 2007). Photo-scanned
textures give the colour, and their height is built into the rock, so its outline is as detailed as its face.
Boulders and slabs start with rougher faces (*Roughness* 1.7) and deeper textures (*Texture depth* 1.6): they are seen from close by.

Code: `src/orrunfx/rocks/` (shapes, types, presets, groups), `src/orrunfx/core/rock_nodes.py`, `src/orrunfx/fields/ground.py`
(texture layers), `native/orrunfx-core` (the loops).

## Limits

- Copies of one variant are alike; raise *Different rocks* for more.
- A preset built very fine takes longer: *Detail* 2 takes about four times the memory.
- The colours need the *Ground textures* component (155 MB, free, CC0). Without it rocks get simple made-up
  surfaces in the same colours, with less convincing detail.

## Licences

All code is ours. The Blender add-ons LITHI and Lithos Terrain and Blender's own Rock Generator are GPL: their lists of features and
settings were read, no code or assets were used.
