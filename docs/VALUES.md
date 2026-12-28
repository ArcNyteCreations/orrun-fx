# Values, materials and the other nodes from Blender

The Graph has a second kind of wire beside geometry: a **value** wire. It carries a formula, not a list of numbers. The same
wire can colour a material, move points, fill a volume or place copies, and it is worked out where it is used. In Blender these
are Geometry Nodes fields and shader nodes; here they are one thing.

Every Blender 5.3.1 node that was missing on 22 December 2026 is listed in `tests/data/blender_nodes.txt` with the node that does
its job here. A test checks that every node named there exists, with that setting and that output; how close the numbers are is
checked by the tests named in the plan. "Where it differs from Blender" below lists what is not the same. Compositor nodes are left out on purpose. The plan and its checks are in
[plans/blender-nodes.md](plans/blender-nodes.md).

## Values

- **Sources:** Number, Vector, Colour, Position, Attribute, Time.
- **Maths:** Maths, Vector Math, Integer Math, Boolean Math, Compare, Switch, Choose, Mix, Map Range, Clamp, Curve, Colour
  Ramp, rotations and matrices.
- **Textures:** Noise, Cells (Voronoi), Waves, Magic, Bricks, Checker, Gradient, Gabor Texture, White Noise Texture, Radial Tiling. They
  give Blender's numbers, on the processor and on the card.
- **On geometry:** Store Named Attribute stores a value on points, corners, faces or the whole; Set Position moves points; Group by
  Value picks them.

An input without a wire is a slider. A wire of another kind is turned into what the input takes, as Blender does it: a number
fills a vector, a vector becomes its average, a colour becomes its brightness.

Moving a slider changes numbers, not the program, so nothing compiles again. There is one exception, the same as for the app's other
materials: Metallic, Coat, Sheen, Transmission, Subsurface, Anisotropy, Film thickness and Diffuse roughness on Surface, Anisotropy
and Diffuse roughness on Lobe, and Opacity bring in code of their own when they leave "off". The first move away from off (or back to
it) makes a new program; every move after that does not.

## Code

The **Expression** node is your own small program as a value, with the language of Point Code ([EFFECTS.md](EFFECTS.md) "Point code"):

```
n = noise(@P * $a)
out = vec(0.02)
if n > $b: out = vec(1, 0.3, 0)
```

`out` is the result, and it needs a value before the first `if`; `out2` and `out3` are two more if you set them. `$a` to `$d` are the inputs, which take sliders or wires of
any size. It can't change attributes and has no `time`: wire Time into an input. It takes the place of Blender's Script node,
and it runs on the graphics card.

## Materials

Material Output puts a look on geometry. Leave its geometry empty and give it a name, and everything that uses that material
takes the look, simulated objects too.

- **Principled BSDF** is the full material (Blender's Principled BSDF). **BSDF** is one part of it: matt, glossy, glass, metal,
  see-through, sheen, skin, toon, glow or holdout. **Mix Shader** mixes or adds, up to 24 lobes.
- **Principled Volume** is what is inside gas or a closed mesh. Alone it shows no surface; add a glass surface with Mix Shader for a jar of
  it. A filled shape is 96 voxels long and counts as one of the six volumes a shot can hold.
- **Holdout**, a Lobe, cuts a hole in the alpha of the EXR. The PNG has no alpha, so it is black there.
- **Bump** and **Displacement** shape the surface; **AOV Output** writes a value into the EXR.
- **Interior Room** is a furnished room behind a flat window: walls, a sofa, a table, a cupboard, a lamp, a picture and curtains
  that shift behind the frame as a real room's do. Wire its Light into a Surface's Glow colour (Glow 1, a black Colour, a low
  Roughness for the pane). Rooms lie side by side along the wall; give them the spacing of the windows and slide them with
  Move. Lit rooms is the share with the lamp on. It costs about as much as a texture, and nobody can walk in.
- **What the surface knows:** Coordinates, Camera Data, Geometry, Object Info, Light Path, Wireframe, Fresnel, Corners
  (ambient occlusion), Bevel (bevel), Ray, Shader to RGB, Light Info, Light Falloff, Gas Info, Vector Transform.

Shader to RGB is the light of the lamps as a colour, without noise. Put it through a ramp into a glow lobe for drawn looks. Unlike
Blender's Shader to RGB it works in film renders, but it does not see light that comes from other surfaces.

The Solid view and the live view show a look in one colour. Rendered and final renders show all of it. Values that look at whole
geometry (the next sections) can't run inside a material: store them with Store Named Attribute and read them with Attribute.

Glowing gas is lit up as a light: light samples find it, so a small bright flame no longer needs luck.

## Copies

Instance on Points puts a geometry on every point without making it real, so in the Graph a million trees cost one tree and a million
places. Views and final renders keep one shape for all copies of a mesh too, once they come to more than 100,000 triangles in all. Laid out
one by one are copies of curves, points and hair, copies a material fills, and glowing ones up to a million triangles. In a material,
Object Info gives each copy its own number, place and random number. Transform Instances, Set Instance Transform and Instance Info work on them; Split to Instances makes one copy of each part; Geometry to Instance with several wires is
Blender's Collection Info. Nodes that need real geometry make them real by themselves, or use Realize Instances.

## Looking at other geometry

Geometry Proximity, Sample Nearest, Index of Nearest, Raycast, Sample UV Surface, Sample Index, Evaluate on Domain, Blur, Accumulate Field,
Attribute Statistic and Clusters. Attribute Transfer brings attributes from one geometry to another by place, order or number.

## Volumes

Mesh to Volume and Volume Cube make fog and distance volumes, Import VDB reads them. Sample Volume, Volume Gradient (gradient,
curl, divergence) and Volume Info read them; Clip, Combine, Move and Set Volume Background change them; Distribute Points in Volume scatters.

## Shapes and curves

Points to Curves, Mesh to Curve, Quadrilateral, Fillet Curve, Reverse Curve, Set Curve Normal, Sample Curve, Spline Parameter, Point
of Curve; Shortest Edge Paths and its two readers; Bounding Box, Convex Hull, Duplicate Elements, Merge Points, Sort; Material Selection and
Replace Material. Curve to Tube takes an outline and follows Set Curve Normal.

## Camera, bones, sound

Active Camera gives the shot's camera, Is Final Render is on only in final renders, Bone reads a joint of a rig, and Sample Sound Frequencies
gives how loud a sound is between two pitches. A graph that reads the camera cooks again when the camera moves, on every frame for a
camera that moves during the shot. What feeds a simulation sees the camera the shot starts with.

## Files

Import CSV (CSV), Import Shape (PLY, STL, OBJ), Import Text, Import VDB, Image and IES Texture (IES). They read the file again
when it changes on disk.

## Pictures

Image reads a picture as colour or as data; Image Info gives its size. In a material its coordinates are the UVs unless a wire
says otherwise.

## Text

Text wires carry words. Join Strings, Format String, Edit String, Find in String, String to Value, Value to String and Tag Filter work on
them. A list of texts is points with a text each: Split String makes one, Names lists what a geometry holds, and Sample String
reads one back. **Text to Shape** makes solid letters, flat ones or curves, with any font file; Inter, Rajdhani, Cinzel and EB Garamond come with
the app (type the name). It can slant letters, make them thicker or thinner and round the edges of solid ones. With *Read marks* on, `[b]`, `[i]`,
`[u]`, `[sc]`, `[c1]` to `[c9]` and `[k=0.1]` change letters inside the text; a number is kept as the attribute `style`. **Text Along Curve** lays
letters along a curve. Texts in a glowing frame: [WINDOWS.md](WINDOWS.md).

## Functions, lists and bundles

- **Function Input** marks what a value depends on, **Function** gives it a value, and **Repeat Function** feeds the result
  back in a number of times. These are Blender's closures and shader repeat zones.
- **Create List**, **Field to List**, **Separate Geometry** and **List Length** work on lists, which are points with a value each. Sort and Value at
  Number work on them too.
- **Combine Bundle**, **Separate Bundle**, **Join Bundle** and **Bundle Item Names** send several things of any kind down one wire.

## Where it differs from Blender

- Numbers worked out on the card may differ by up to 0.0006, because cards round arcsine and sine differently.
- Sample Sound Frequencies can differ by up to 0.1 where a sound starts suddenly: Blender rounds its window to a time grid.
- Our bones have no envelope, so that output doesn't exist.
- Light Info's lamp number is a setting. A wire can't change it from place to place.

- Numbers are 32-bit, whole numbers too, so a whole number above 16,777,216 loses its last digits.
- Wavelength can differ by 0.0002: Blender works its colour matrix out from its colour settings.
- The Set and Get Geometry Bundle nodes carry whole bundles in Blender. Here an attribute on the whole geometry carries one value.
- Shader to RGB takes any shader in Blender. Here Shader to RGB gives the light and you colour it.
- Blender's Switch, Index Switch and Menu Switch also switch shaders. Here Mix Shader does that, with 0 or 1 as its factor.
- Object Info's colour is the object's material colour and its number is its place in the scene; neither can be set by hand.
- The app has no object groups. In place of Collection Info, wire the objects into Geometry to Instance.
- Curves Info can't be read inside a material: store what Spline Parameter gives with Store Named Attribute first. It has no thickness.
- Field to List makes lists of numbers, vectors and texts, not of matrices.
- Image Info gives width, height, shape and whether the picture is see-through, not a movie's length and speed.

## For contributors

`core/values.py` holds the formula type; `core/value_ops.py`, `texture_math.py` and `radial_tiling.py` the functions; `value_node`
in `core/value_nodes.py` and `geo_node` in `core/value_geo_nodes.py` register nodes. `render/look_code.py` writes a look as Slang for
`experimental/orrun-render/src/orrunrender/slang/matgraph.slang`. Scenes without a node material and without glowing gas keep the
program they had, bit for bit.
