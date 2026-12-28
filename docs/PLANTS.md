# Plants, scattering, climate and signs of life

Trees, shrubs, grass, flowers, ferns, vines and mushrooms, of this Earth and of none, grown from numbers; a tool that scatters
anything on anything; and what makes a wood look lived in. Code: `src/orrunfx/plants/`, `src/orrunfx/scatter/`,
`src/orrunfx/climate.py`, `src/orrunfx/usermaps.py`. Build plan: `docs/plans/vegetation.md`.

## Start here

| You want | Do this |
|---|---|
| One tree | Library > Plants > *Oak*, or `plants_add("one oak")` |
| A wood on your terrain | Library > Plants > *Whole landscapes*, or `plants_add("broadleaf forest")` |
| Old logs, burrows, a deer path | Library > Plants > *Signs of life and age*, or `life_add("old logs")` |
| Rocks, lamps, crates, anything | **Scatter Objects**, with your things wired in |
| A map only your story needs | World > Terrain > your maps, give it a name; `own_map_add("...")` |

`plants_add` puts a Climate node down when the scene has none, set to where those plants live. When the scene has one in which
they can't live, the answer says so. `plants_list` names every plant, landscape, sign of life, climate and setting.

## A plant is numbers

A **Plant** node starts from one of 45 species. Each has about 240 settings in parts (crown, branching, rules, wood, leaf,
flower, herb, needs), all in the Lens's *Plant* section: a dot marks what you changed, and each goes back on its own. **Change
Plant** sets one of them in the graph, so an expression or a key can drive it. **Blend Plants** mixes two species number by
number: half oak, half something else.

**Age, seed, vigour** give each plant its own look. **Room round it** goes from 0 (grew in a dense wood: tall, narrow, bare
below) to 1 (alone in the open: about a third lower, half as wide again, branched near the ground).

### By hand

*Draw and trim branches* in the Plant section opens Plant mode in the shot. **B**: drag from the wood outwards and a branch grows
along the line, with the species' thickness, side shoots and leaves. **T**: drag over what should go. Every stroke is one undo step,
kept in a **Draw Branches** or **Trim Plant** node (`plant_shape` for scripts). Draw Branches also takes curves from any node, and with
*Only these* the first line is the trunk. A cut takes what was drawn before it, not after. Trim Plant can also top a tree or
strip it as high as animals reach. This is for a plant that stands alone; to scatter a shaped one, wire its Generate Plant into Scatter
Things.

### How trees grow

Two ways, chosen by `branching.how`:

- **grow**: buds compete for free space and light inside a crown that widens with age (Palubicki and others 2009; Runions and
  others 2007). Walls, shade, neighbours and cuts all change the result.
- **rules**: Weber and Penn (1995), with every control of Blender's Sapling add-on (table below).

Height, trunk and crown at each age follow curves checked against the Tallo database of measured trees (Zenodo 6637599, CC BY
4.0): every species it covers lies between its 5 % and 95 % marks, except the Lombardy poplar's crown, which was bred narrow.

### Leaves and bark

Leaves are made here from outline, lobes, teeth, veins, fold and curl. Their colour comes from how much chlorophyll,
carotenoid, anthocyanin and brown they hold (a small model after PROSPECT), so spring, autumn, drought and leaves of no known
colour are one model. Light passes through them. Bark is made from settings too: furrowed, scaly, plates, rings, smooth.

### Plants of no known world

Tint filters over the pigments, twisting limbs, crowns of any profile, and light: from the veins of leaves, from cracks in wood,
from flowers. **Glow by**: always, *near* (wakes as someone comes, through **Plant Collision**), or *map* (wherever a map of yours is
strong). **Drifting Spores** lets motes, pollen or lights drift off a plant on the wind.

Grass has **Worn** (Low plant, `herb.worn`, 0 to 1): the share of blades that wind, feet and animals have got at. Some are snapped and
hang over, some bitten off with a blunt end, some lie flat, some are dry and pale, and a patch is made of nine different tufts, not three.
0, the setting of every species, is fresh grass.

## Climate and season

Climate is data on an area; nothing is simulated. A **Climate** node is one of 12 kinds (temperate, boreal, savanna, desert and
others) or your own numbers: warmth, summer to winter swing, wetness, latitude, colder with height, warmer on sunny slopes.
**Climate Area** puts another climate in a circle, an outline or where your map is strong; areas blend at their edges. The year can
have any length and tilt.

Each species knows what it can live in. Where it can't, it doesn't grow; near its limits it is smaller and poorer. The date
moves everything together: buds, leaf fall, flowers, dry grass, snow on the ground. **Climate to Attributes** writes snow, dryness
and warmth onto any surface for its look. Hollows gather rain, so they are wetter only as far as there is rain to gather; the banks of
rivers and lakes are wet anywhere.

## Scatter anything

**Scatter Objects** (any geometry), **Scatter Plants** and **Plant Community** share one engine (`orrunfx.scatter`):

- **Where**: on a terrain or any surface, inside a closed shape, or along curves. **Scatter Filter** takes height, slope, facing, hollows,
  wetness, distance to water, shade, snow, a material, any attribute or your map, with soft edges; several multiply. **Scatter Proximity**
  keeps a layer close to another or clear of it.
- **How many**: density, evenly spaced or loose, distance apart, room for each one's own size, clumps, patches.
- **How each stands**: size, size by a map, turn, lean, follow the slope, face a way, sink, lift, flip; which thing, by share, in
  order or by an attribute.
- **For the camera**: fade out with distance, leave out what the view can't see, with a margin.
- **By hand**: paint more, erase, put one, move, scale, turn, pin, take away. In the shot and on the map card. Changes stay when
  the settings change. Along curves with Even on, another density is another row: changes wait for the row they were made in, and
  what is pinned stays.

The result is light copies: one shape held once, drawn at many places, in the view and in final pictures. 1 km² of forest with grass is
887,000 plants that share their shapes. On an RTX 4090 the app takes 3.4 minutes from asking for it to showing it, holds 9.8 GB of memory at most,
and then draws it in 35 ms a frame in Solid and 44 ms in Rendered (`tests/app/plant_shots.py`, 2026-12-24).

## Your own map

No special map exists until you add one. It has the name you give it and shows on the terrain map card. Paint it, draw lines and closed outlines
through points, set spots, or fill it from the land (height, slope, hollows, wetness). Lines that cross add up, so where two meet the
map is strongest; it can also take the strongest. **Paint Map to Attribute** hands it to anything: scatter rules, climate areas,
glow, a look. **Paint Map to Terrain Mask** hands it to terrain nodes.

## Signs of life and age

**Dead Wood** makes a fallen, standing dead, felled or hung-up tree, a stump, a log or a broken branch from any species. *Years* takes it from
fresh to nearly soil: leaves go first, then twigs and bark, then moss, sinking and break-up, faster in warm wet climates. It can be
snapped, sawn, uprooted with its root plate, or charred. **Animal Signs** makes leaf litter, burrows, ground nests and prints.
Browsed bushes are bare as high as an animal reaches. A **Trail** finds its own easiest way between points, or
follows your line; growth on it is trodden down, and **Footprints on Path** leaves tracks.

## Wind

**Plant Wind** bends trunks from the foot, sways branches by how thick they are, flutters leaves, and runs gusts over the
land. Copies share a few poses, so a forest moves for the price of a handful of trees; the nearest have a motion of their own.
**Plant Collision** leans plants away from (or towards) what passes. For single blades that touch each other, wire them into the
**Fiber Solver**.

*Move in the wind* in the Plant section (`plants_wind` for scripts) puts that node behind what grows the plants, and wires in every
Wind, Fan, Whirlwind and Turbulence of the scene (docs/FORCES.md). A force added later is wired in by itself. Plants then bend in
the same air as cloth, hair and smoke, on top of the node's own Wind, which starts at 0 when the scene has such a force. In a
force's Weights, `plants 0.5` is all plants and `ferns_wind 0` the plants of one wind node. What acts on mass (Push, Magnet, Spring,
Drag, Bend) does not move plants. A force that rides on a box blows from where its own position says, and one whose speed is
keyframed rushes its gusts past plants while it changes; the node's own keyframed wind does not.

## Distance

In a final, trees within 2.5 times their height of the camera have leaves of their own, each at its true size. A layer of trees has about a
million between them: the nearest keep every one and those behind them have a half, a quarter or an eighth as many, larger ones. Needles come by the shoot, some
forty on each at their true size, and a shoot counts as one leaf. *Every leaf up close* turns that on in the view too, or off. A single tree from Generate Plant has all its leaves in a final (*Every leaf*), and so
has a tree that has just come down (Dead Wood; needles are fewer there).

Small plants that fade out (*Small plants to*, *Low plants to*) are only laid where the camera can see them, so grass over many square kilometres costs what the
nearest few hundred metres do.

Everywhere else there are four levels: close, near, middle, far. Simpler ones have fewer, larger leaves. How much larger, how many twigs, and a slight tint are
solved so that the plant covers the same part of the picture in the same colour (`python -m orrunfx.plants.match` writes
`plants/data/levels.json`; run it after a species' numbers change). `tests/plants/test_plant_match.py` holds both within 5 %. A species
you made yourself is solved the first time it is drawn far away.

In the app a forest too large to draw as it is keeps each different tree once on the graphics card, and draws it wherever it stands. Every
tree and every branch of leaves gets as much detail as it is large on screen, about 4 million triangles in all, picked again as you move.
Copies of hard things (machines, stones, buildings) are drawn the same way, but keep their shape: a lighter version is used only where
its surface lies less than half a pixel from the real one.
The Rendered view traces the same copies as a final does.

A wood is made ready once for a final. The frames after it, a second camera and the other eye of a 3D pair use what is on the graphics
card again, as long as only the camera moves. Something that changes, such as wind or a simulation, is made ready for each frame.

## Against Blender

Read from Blender 5.3.1 and its add-ons: names only, no code.

| Blender | Here |
|---|---|
| Scatter on Surface | Scatter Objects: density or amount, share shown in the view, even or loose, distance apart, masks, align and which side is up, offset, random turn, scale, flip |
| Instance on Elements; instancing on vertices and faces | Instance on Points, Instance on Elements (pick by number or at random, scale by face area, corner and edge offsets) |
| Randomize Transforms, Random Rotation | Randomize Transforms; Scatter Objects has *Lean at least* and *Lean by chance* for the least and most zenith |
| Array | Instance Array |
| Particle instancing (weights, pick random, whole collection, keep rotation and scale) | Scatter Objects: shares, in order, together, keep its own turn |
| Children (count, radius, roundness, length, parting) | Duplicate Hair Curves, Fur, partings in Groom Strokes |
| Clump, Curl, Frizz, Noise, Braid, Roll, Rotate, Displace, Smooth, Straighten, Shrinkwrap, Trim, Blend, Duplicate, Set Profile | Clump, Curl, Frizz, Noise on, Braid, Roll, Rotate, Displace, Smooth, Straighten, Lay on Surface, Cut or Grow, Blend, Duplicate Hair Curves, Set Hair Curve Profile |
| Kink (wave, curl, braid, spiral), twist, roughness | Kink Hair Curves, Twist Hair Curves, Frizz and Noise |
| Guide index map; hair surface geometry | Create Guide Index Map; Curve Geometry |
| Curve sculpt brushes | Groom Curves |
| Weight paint and textures driving density and length | Your own map, painted masks and any attribute, on every rule |
| Instances rendered without copying | Yes, in the view and in finals |
| Simplify; camera and distance culling | Levels, *Fine*, fade out, leave out what the view can't see |
| Translucent leaves, alpha cut-out | Two-sided leaf look; leaves have their true outline, so no cut-out is needed |
| Wind field, Turbulence, Vortex; weights per object | Plant Wind, with the scene's forces wired in; Weights of a force |

**Sapling** (Weber and Penn): levels, shape and custom shape, base, branch count, rings, distribution, length and its variation, joints, curve,
curve back, splits with their angle, height, bias and by length, attraction up, outward, down angle, turn, ratio and its power, taper,
flare, pruning envelope. All in `rules.*` and `wood.*`. **Modular Tree**: pipe-model thickness is `wood.power`, gravity `branching.droop`,
growth is *grow*.

### What Blender has and this doesn't

- **Hair Dynamics' Stretchiness, Time Scale and randomness settings.** Our fibres keep their length exactly, and run in real time;
  to vary stiffness, vary thickness.
- **Collider's Softness, Margin, Filter and Error Threshold.** Fibres touch at their own thickness, and what they touch is what you wire in.
- **Sapling's armature.** Wind needs none here, and a plant can't be posed bone by bone. Bend it with curves or trims.
- **Blender's viewport particle display options** and its **boids, fluid and keyed particle solvers**: not plant features.

### Speed against Cycles

The same oak, same mesh, sky, camera and 256 samples at 640 x 640 on an RTX 4090 (`scripts/compare_plants.py`, 2026-12-23):

| | Triangles | Drawing, ours | Drawing, Cycles | With preparing, ours | With preparing, Cycles | Mean colour apart |
|---|---|---|---|---|---|---|
| Branch close up | 28.7 million | 0.9 s | 6.1 s | 5.4 s | 15.0 s | 1.2 % |
| Whole tree | 0.3 million | 0.7 s | 0.9 s | 5.2 s | 3.7 s | 1.0 % |
| Wood | 9.2 million | 0.9 s | 1.2 s | 5.8 s | 2.2 s | 2.3 % |

Ours draws faster in all three. Starting the renderer takes 4.5 to 5 s whatever the scene, so one small picture on its own is done sooner in Cycles.

### Known limits

- Motion blur takes a plant's sway as a straight line over the shutter, so a very long exposure in a gale draws arcs as chords.
- Glowing copies past a million triangles light their surroundings by chance hits only, which is noisier.
- A trunk made as a field model stands still in wind; its mesh form moves.
- Rubbed bark along trails isn't made yet.
