# Villages, buildings and ruins

Say who lives somewhere and get their settlement on your land: every building with a reason to be there, real inside and out, and
any of it aged into a ruin. Code: `src/orrunfx/village/` (what is built), `src/orrunfx/core/village_nodes.py` (the nodes),
`src/orrunfx/core/village_commands.py` (the commands). Build plan: `docs/plans/village.md`.

## Start here

| You want | Do this |
|---|---|
| A whole place | Library > Buildings > *Farming hamlet* and 14 more, or `village_add(work={"farming": 1})` |
| It on your terrain | `village_add(on="land")`, or wire the terrain into **Village Layout** |
| One house | Library > Buildings > *Cottage* and 25 more, or `building_add("cottage")`. On a terrain it stands on a level place of banked earth |
| A ruin | Library > Buildings > *Ruined keep* and 5 more, or `building_add("keep", age=1.0, cause="attack")` |
| One wall, roof, stair, floor, fence or table | The building part nodes: Tab, then *Villages and buildings* |

`village_lists` names every people, kind of work, leader, faith, style, building, rule and setting.

## A village is three steps, and each can be changed by hand

1. **Village Population** says who they are: the people (human, elf, dwarf, orc, or your own body height and household), the size
   (village, town, city, capital), how many, what they live from, how rich and how evenly, who leads, how threatened, what faith.
2. **Village Buildings** turns that into a list, each with its *why*. The rules are a table, not code: *Own rules* takes rows that
   replace or add to the usual ones, and mean the kind they name (a tavern in an elven village is then a tavern, not a pavilion). *Leave out*, *Changes* and *Added* hold what you decided on single buildings.
3. **Village Layout** finds each a place: streets first, then what must stand together or apart (the smithy off the thatch, the
   smokehouse by the water at the edge), a way to every door, a wall when they need one. Ways keep to a limit people can walk (a
   street rises 12 cm a metre, a lane 16, a path 22, a doorstep path 30), also where two meet, and none runs through a building.

**Build Village** makes the geometry. A change in one step reaches the later ones, and what you pinned stays where it is:
`building_change(node, "house 2", at=[60, 12], turn=90)` moves a house, and the paths and the others arrange round it.

A building you changed stays when the rest of the village shrinks. `building_change` refuses what can't be built, and says when a
wing, lean-to, loft or chimney found no room.

`village_read(node)` says what stands where and why, what found no room, and the steepest path.

A village stands on a terrain or on flat ground, not on a mesh. A second one on the same terrain goes on from the land as the first
left it, and keeps clear of it.

**On a terrain** the layout levels a pad under each house and a bed under each street. The levelled land comes out of the *land*
output (the rest of your land is untouched, bit for bit). The *built* and *fields* outputs are maps: give *built* to Scatter Objects
as a rule and no tree grows through a roof.

## Peoples

Humans, elves, dwarves and orcs don't only differ in size. A people that builds in its own style has its own kinds of building
(`OWN` in `village/people.py` says which stand for which, `village/folk.py` makes them). Give them another style and they build
ordinary houses in it.

| People | What they build | Where it comes from |
|---|---|---|
| Elves | Homes on platforms where great silver trees divide (each grown by the plant system from its own seed, its limbs led round the hall), stairs that wind round the trunk, bridges of woven branches between neighbours, open halls of ribs under roofs like leaves, bowers on the ground, a spring under arches, lamps | [Flets](https://tolkiengateway.net/wiki/Flet) and [the houses of Middle-earth](https://www.wikiwand.com/en/articles/Architecture_in_Middle-earth); [grown houses](https://en.uesp.net/wiki/Lore:Arboreal_Architecture) |
| Orcs | Hide tents on crossed poles, the chief's tent over giant ribs, skulls and bodies on pikes, a war fire, a forge under hides, a beast pen, lookouts, a wall of sharpened stakes that lean out | [Orcs in lore](https://en.uesp.net/wiki/Lore:Orc) |
| Dwarves | A carved gate in the rock, homes dug into mounds behind fronts of cut stone with round doors, square stone houses, mines | [The houses of Middle-earth](https://www.wikiwand.com/en/articles/Architecture_in_Middle-earth) |

**What a place lives from shows.** Where mining is more than 30% of the work there is a timbered mine mouth in a crag with rails and
carts, shafts with a windlass, spoil heaps, ore washing and smelters ([how old mines worked](https://en.wikipedia.org/wiki/Mining_and_metallurgy_in_medieval_Europe)).

**Variety** (Village Population) says how far houses go their own way. In a town rich families build in brick, half timber or stone
and poor ones in thatch and rubble, each with its own wash, paint, timber, roof and pitch. At 0 all are by one hand. Villages show
less of it than towns. A style of your own is kept to as you made it, apart from small shifts of colour.

These kinds have no rooms inside yet, and *wide*, *storeys*, *roof* and the like do nothing on them. **Gap**: their old age is simple
(hides rot through, fires go out, bridges and fences fall); trees and rocks stay as they are.

## In the shot

*Edit buildings in the shot* on any node of a village, or *Village Mode* in the mode list, draws the plan of every building over the
shot. Click one, or find it by name on the sidebar's Tool page, which also says why it stands there. Drag it to a new spot; **[** and
**]** turn it by 15 degrees; **Delete** takes it out. Its age, width, depth, storeys and roof cover are on the same page, and *As it was*
takes back everything changed by hand. The ways and the other buildings arrange round it. Each change is one undo step.

## A building

A **Building** node makes one of 46 kinds for any of the peoples: doors, ceilings, stairs and furniture follow the body height.
Size, storeys, roof, cover, pitch, wing, lean-to, loft and chimney can each be set or left as they come.
**Building Style** starts from one of twelve styles (timber and stone, half timber, stone and slate, log, mud brick, elven, dwarven,
orcish, colony, brick and tile, limewashed, shanty) and changes any of 30 settings; **Change Style** sets one of them in the graph.

| Detail | What is made |
|---|---|
| far | Plain walls and roofs, for the distance |
| village | Every stone, slate and straw outside, no rooms |
| hero | Rooms, stairs, hearth and furniture as well |

*By distance* (Build Village) picks between far and village by the camera; *One goes into* names the buildings made at hero. The
outside of a house is the same at village and hero, so a cut from the street into the room matches. Doors and shutters hang on
hinges: *Doors and shutters* opens them and can be animated.

**Library models** (Building, Build Village; off by default) puts the Library's free scanned jar, bowl, plate and barrel in place of ours,
as large as ours so that they stand right for elves and orcs too. *Library > Get missing models* fetches them (about 12 MB, CC0, Poly
Haven); without them our own shapes stay.

## Age and ruin

**Age** goes from 0 (new) by 0.2 (lived in), 0.4 (worn) and 0.7 (abandoned) to 1 (a ruin). **Cause** says what did it: *time* rots the
wood first, *fire* takes roof and floors and leaves the walls, an *attack* opens breaches. Members go by weakness, what they held up
goes after them, and rubble is laid on what lies under it. **Looked after** keeps parts whole: `front, roof`. **Ages differ**
(Build Village) puts new houses among ruins.

## Numbers

Measured with the nodes' own settings on four cores of a cloud machine without a graphics card that was busy with other work:

| Place | Buildings | Pieces | Layout | Build | Peak memory |
|---|---|---|---|---|---|
| Village of 100 people | 27 | 699,000 | 0.4 s | 44 s | 2.2 GB |
| Town of 1,000 people | 251 | 2.1 million | 7 s | 72 s | 4.2 GB |

Layout alone, with every building placed on flat ground: a town of 5,000 (1,244 buildings) 82 s, a city of 10,000 (2,391) about 60 s, a
capital of 40,000 (8,553) 290 s. Their geometry has not been built and measured; *By distance* is meant for them.

*Stones to* and *Fineness* bring the pieces and the memory down. Pieces are copies of shared shapes. Pictures in looks are kept packed, once for the whole scene.

## Next to Blender

Feature by feature against Blender's modifiers and its three building add-ons (list read 2026-12-23; the add-ons are GPL or MIT and
nothing was copied from them).

| Blender | Here |
|---|---|
| Archimesh rooms, doors, windows, shelves, stairs, tile roofs | Building at hero, Wall, Roof, Stairs, Furniture |
| Archimesh books, lamps, columns | **Gap** as nodes of their own |
| Archimesh kitchen cabinets, venetian blinds, roller and Japanese curtains | **Gap**: modern fittings; import them as models |
| Archipack walls, doors, windows, slabs, fences, stairs, floors, roofs | Wall, Stairs, Fence, Floor, Roof |
| Archipack roof trusses as an object | A Building's roof has rafters and battens at hero; **gap**: no trusses with tie beams, and no node of their own |
| Archipack paid: beams, own wall and door types, terrain with roads | Building Style, Own settings, Village Layout |
| Archipack paid: 2D sections, SVG plans, measure tool | **Gap**: drawings, not film |
| Building Tools floor plans | A Building's *plan* output has its outside walls, rooms and doors as curves; **gap**: drawing your own plan |
| Building Tools balcony | **Gap** |
| Buildify module kits along a footprint | Village rules and styles; **gap**: a building on any drawn outline |
| Buildify OpenStreetMap | **Gap** |
| Array, Mirror, Boolean, Solidify, Bevel, Skin | Field and geometry nodes (docs/FIELD_MODELING.md) |
| Screw for spiral stairs | Stairs, *winding* |
| Build (construction reveal) | **Gap** |
| Explode, Cell Fracture | docs/DESTRUCTION.md |
| Wireframe, Lattice, Curve, Simple Deform, Displace, Shrinkwrap, Remesh, Decimate | Not part of this kit: general mesh tools |
| IvyGen | Moss and grass on old buildings, ivy as a plant (docs/PLANTS.md); **gap**: no ivy that climbs a wall by itself |

Other gaps: rubble is laid by rule and not dropped by the rigid solver; your own room layout by hand; town walls, towers and fences age by
time only, whatever the cause; *Looked after* counts for the whole village, not one building; carved mouldings.

## Credits

The surface pictures in `src/orrunfx/village/pictures/` are made by `scripts/village_pictures.py` from Poly Haven scans, CC0-1.0.
