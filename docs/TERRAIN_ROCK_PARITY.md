# Terrain, rocks and displacement: Blender's settings and ours

Rule (Arc, 2026-12-23): nothing we make may be worse than Blender, and users get the settings Blender gives. This lists every
setting Blender has for this area and where ours is. Read from Blender's manual (Displacement, Adaptive Subdivision) and from the
property lists of its own free add-ons: A.N.T. Landscape, Landscape Eroder and Rock Generator. They are GPL: the settings were
listed, no code was copied.

**Have**: same control. **Better**: does more, or does it without setup. **Other way**: same result by another control.
**Not yet**: a gap.

## Displacement (materials, Displace modifier, adaptive subdivision)

| Blender | Ours | |
|---|---|---|
| Displacement node: Height, Scale | *Texture depth* (Terrain To Field Model, Rock) times each photo-scanned surface's own height | Better: heights are in real metres to begin with |
| Displacement node: Midlevel | *Midlevel* | Have |
| Displacement node: Normal input | the field's own surface direction | Other way |
| Object space / world space | world size, like world space; a rock's scale changes its texture with it | Have |
| Method: bump only | *Texture depth* 0 | Have |
| Method: displacement only | *Bump strength* 0 | Have |
| Method: displacement and bump | the default: bump holds only what is finer than a cell | Better: nothing counts twice |
| Vector Displacement node (overhangs from a texture) | terrain overhangs come from *Terrain Cliffs* | Not yet: vector displacement maps |
| Displace modifier: Texture, Strength, Midlevel, Direction (normal) | *Field Texture Displace* for any field; *Terrain Image* for height pictures (with *Midlevel*, *Turn*, *Repeat*, *Blur*, ten ways to mix) | Have, except Midlevel on *Field Texture Displace* |
| Displace modifier: Direction X, Y, Z, RGB to XYZ | terrain moves along Z, fields along their surface | Not yet: other directions |
| Displace modifier: Vertex group | *mask* input: altitude, slope, flow, curvature, noise, paint strokes or a picture | Better |
| Dicing rate, render and viewport | *Fine cell* and *Far detail* in metres | Other way |
| Offscreen scale | rings: the cell doubles with distance from the camera's path, so what lies behind keeps its shadows | Other way |
| Max subdivisions | *Brick limit* | Have |
| Dicing camera | *Follow Camera*: the detail is built once along the camera's whole path | Better: nothing crawls in a moving shot |
| Different displacement per instance (Cycles can't) | rock *variants* | Same limit: copies of one variant are alike |

## A.N.T. Landscape

| Blender | Ours | |
|---|---|---|
| Subdivisions, mesh size | *Macro cells*, *Far detail*, *Tile size* | Have |
| Random seed, noise offset X/Y, size X/Y, noise size | *Seed*, *Move*, *Stretch*, *Size*, and *Turn* | Have |
| Offset Z, size Z (another slice of 3D noise) | *Seed* | Other way |
| Noise types: multi fractal, ridged, hybrid, hetero terrain, fBm, turbulence | *Pattern* multifractal, ridged_multi, hybrid, hetero, fbm, turbulence | Have |
| Distorted noise, distorted hTerrain, vlNoise turbulence and hTerrain, another noise, noise rocks | any pattern with *Distortion* and any *Base noise* | Have |
| Marble with bias, sharpness, shape (ring, swirl, wave and so on) | marble, waves, rings, spiral with *Band shape* and *Sharpness* | Have |
| Strata hTerrain, shattered hTerrain, slick rock | terraced, any pattern on the *cells* base, slickrock | Have |
| Double multi fractal | two Terrain Noise nodes joined by *multiply* | Other way |
| Planet noise and the *Sphere* option | | Not yet: whole planets (terrain is a flat world) |
| Blender texture as the noise | *Terrain Image* | Other way |
| Noise basis: Blender, Perlin, Voronoi F1 to F4, F2-F1, crackle, cell | gradient, value, voronoi F1 to F4, edges, crackle, cells | Have |
| Distortion, soft/hard, depth, dimension, lacunarity, offset, gain | the same names | Have |
| Amplitude and frequency (turbulence) | *Dimension* and *Lacunarity* | Other way |
| Height, invert, offset, maximum, minimum | *Height*, *Invert*, *Height offset*, *Plateau from above* and *below* | Have |
| Falloff X, Y, both, edge level | *Edge falloff* none, x, y, both, round; *Falloff width*; *Edge level* | Better: also round |
| Strata: smooth, sharp add and subtract, quantize | *Terrain Strata* (*Sharpness*, *Amount*), and *Tilt*, *Warp*, *Min slope*; *Rock bands* colours the beds | Better |
| Effect mix: mix, add, sub, mul, abs, screen, modulo, min, max | *Mix*: ten modes, with *Mix amount* | Have |
| Effect types: waves, bumps, zigzag, rings, spiral, dots, blocks, grid, square, crackle, cracks, rock, lunar, cosine, spikes, stone, flat turbulence and Voronoi, gradient, tech | waves (sine, saw, triangle), rings, spiral, dots, blocks, grid, cracks, craters, and the fractals and bases above, chained as often as you like | Have; *tech* and the plain gradient: use a height picture |
| Effect turbulence, depth, size, offset, height, invert | each Terrain Noise node has its own full set | Better |
| Water plane, level | *water* and puddles (Weather), lakes found by the terrain itself | Better |
| Vertex group from terrain, weight from slope | *Terrain Mask* and the six ground weights | Better |
| Land material | six ground layers, each from 15 surfaces | Better |
| At cursor | *Center* | Have |
| Smooth, triangulate, remove doubles | choices of a mesh; ours has none until export | Not needed |
| Refresh, auto refresh, operator presets | the node graph recooks by itself; 28 presets | Better |

## Landscape Eroder

| Blender | Ours | |
|---|---|---|
| Iterations, river, avalanche and diffuse iterations | *Time*, *Steps*, *Passes*, *Thermal passes* | Have |
| Rain on plains, rain amount, rain variance, rain map | *Terrain Climate* (rain shadow), Terrain Mask on *erodibility* | Other way |
| Soil solubility, fluvial erosion rate, slope dependence | *Erodibility*, *Area exponent m* | Other way |
| Deposition rate, carrying capacity, evaporation | scree under steep ground; lakes fill | Not yet: rivers that lay down sand and gravel |
| Diffusion (Kd, amount), avalanche angle (Kt, amount) | *Hillslope creep*, *Talus angle* | Have |
| Output groups: water, flow, scour, deposit, avalanche | flow, lakes, slope, scree weight | Have, except scour |

## Rock Generator

| Blender | Ours | |
|---|---|---|
| Presets | 54, against 6 | Better |
| Number of rocks | *Number of rocks*, *Spread*, *Different rocks*, and Terrain Scatter | Better |
| Scale X, Y, Z as ranges, with skew of the spread | *Size* (x, y, z), *Size variation*, *Variation by axis* | Have, except the skew of the spread |
| Scale displace textures, scaling factor | *Texture size* | Have |
| Deformation, roughness | *Deform*, *Roughness* | Have |
| Detail level, display detail | *Detail cell* in metres; the Solid view picks its own | Other way |
| Smooth factor and iterations | *Smoothing* | Have |
| Random seed, user seed | *Seed* | Have |
| | rock types, joints, cracks, missing blocks, beds with dip and strike, pits, dirt, moss, lichen, snow, ten forms from pebble to cliff | Better |

## Real Snow, and materials painted on land

| Blender | Ours | |
|---|---|---|
| Real Snow: Coverage (share of the area) | the drawn area itself and its strength; *Holds to* bares steep ground | Better |
| Real Snow: Height | *Depth* in metres, *Edge width*, *Uneven depth* | Better |
| Real Snow: Selected Faces | *Lay on land*: outline, brush, line, spot, erase, or any mask | Better |
| Its snow material (micro-displacement, experimental Cycles) | fresh, wind-packed and old snow with their own relief, dirt, soft grain and glints | Better |
| Works on any object | land only; an MPM pour or Weather puts snow on other things | Other way |
| Subsurface scattering in the snow's shader | its blur of the shading, no light through a thin rim | Not yet: true scattering in ground surfaces |
| Texture paint as a mix factor between materials | *Terrain Cover*: rock, scree, dirt, grass or sand where a map says, at its strength | Have |

## Gaps, together

Light scattered through snow;
vector displacement maps; displacing along an axis other than the surface's own; whole planets; rivers that lay
down sediment; a scour map as an output; Midlevel on *Field Texture Displace*; skewing the spread of random rock sizes.
