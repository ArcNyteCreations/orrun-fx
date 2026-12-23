# Node upgrade: the Blender nodes Orrun FX was missing

Asked for by the owner on 2026-12-23 ("Do 1", "1 pr each"): the 227 Blender 5.3.1 nodes marked Missing in
`orrun-fx/effects/BLENDER-NODES.md` (project files; 151 geometry, 76 shader), material graph first, and the slow
long-shot case ("fix the issue next round"). One PR. The same result from field models counts as parity.

## Scope

1. **Material graph.** Looks built from nodes in the one graph: glowing, see-through, layered surface and volume
   looks, on meshes, field models, effect surfaces and simulated objects.
2. **Slow long shots.** Remembered simulation frames leave the graphics card before its memory budget is full, without
   the new frame waiting for it.
3. **Instances.** Copies on points that stay light until something needs their real geometry.
4. **Looking at other geometry.** Nearest, distance, ray hits, copy, blur, accumulate and cluster.
5. **Volume grids.** From meshes and points, with sampling, gradient, curl, divergence, clip, booleans, VDB import.
6. **Curve and geometry tools, rotations and matrices.**
7. **Reading the scene.** Camera, bones, object groups, images and sound; CSV, text, PLY, STL and OBJ files.
8. **Text** as values and as outlines.
9. **Bundles, closures and lists.**

Cleaner glow (glowing gas sampled as a light) follows the material graph if its result passes acceptance 4.

## Out of scope

Compositor nodes (owner's choice). Grease Pencil and Line Art (not decided). Force nodes and force objects (thread
"Build wind, vortex and magnet forces"). USD, Alembic, glTF, FBX and headless rendering (thread "Build file import and
export", which also owns the node type `file_geometry` and `core/file_nodes.py`).

## Design

- **Values are programs.** Two new wire types: `value` (number, vector, colour, rotation) and `shader`. A value is an
  immutable expression over the instruction set of `core/pointprog.py`. The same wire can set an attribute, move
  points, fill a grid or drive a material: it is run by NumPy, fused into a point kernel, or written into the film
  renderer's program. Constants are uniforms, so a slider does not compile anything.
- **One set of textures.** Noise, Voronoi, wave, magic, brick, checker, gabor, gradient and white noise follow the
  published Cycles code (Apache-2.0, credited), once in NumPy and once in Slang.
- **A shader is a weighted list of closures.** Each hit picks one by weight; glow and see-through add up. The
  graph's code sits behind its own define, so scenes without it keep today's program.
- **Material Output** writes the look onto the geometry as an attribute, so Merge, Transform, zones and caches work
  unchanged. A named look can also replace the look of simulated objects.
- Solid view shows the look's colour worked out on the CPU.
- Instances, bundles, closures and lists travel on wires as light Python values; instances become real geometry only at
  a node that needs it. Closures are expanded when the graph cooks.
- Shipped nodes keep their behaviour. The scene format and API numbers are taken when the PR merges.

## Acceptance

1. A test holds the list of the 227 nodes and names for each the node or setting that does its job. It fails for a name
   that does not exist in the app.
2. Each texture, vector, colour, rotation and matrix function agrees with Blender 5.3.1 on stored reference values
   (error under 1e-4, or a stated reason), and its Slang version agrees with its NumPy version.
3. Material closures against Cycles on one sphere scene: mean brightness within 5 %. Film pictures of scenes without a
   material graph are unchanged, bit for bit.
4. Glowing gas sampled as a light agrees with brute force within 2 %.
5. The slow case, measured with a 512 MB budget on an RTX 4080 at 958,334 points: median under 33 ms (was 106 ms).
6. A changed slider in a material does not compile a program (counted, not timed).
7. A scene that uses each new family renders headless and through the app's shot builder, and leaving one out changes
   the picture. Shots for the owner before the merge.
8. A fresh reader checks the result against this plan; its findings are in the PR.
