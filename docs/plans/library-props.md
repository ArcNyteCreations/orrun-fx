# Free props and animals in the Library

**Goal.** The Library's Models start full: about 150 real-looking pieces of furniture, household things, tools, food, lights and
building parts, then rigged animals and monsters, each dropped on the ground at its true size with its real surface.

## Sources and licences

- **Props: Poly Haven** (CC0, https://polyhaven.com/license). Photo-scanned or carefully modelled, in metres. Each was looked at.
- **Animals and monsters: Grab3D** (its licence page says CC0 1.0 for every model). They began as AI-made meshes that were reworked
  by hand, so each says so in its description. Realistic rigged animals under CC0 were not found elsewhere: Quaternius and Kenney are
  low-poly and cartoon-like, and are left out (Arc wants things to look real).
- Its cartoon-like monsters (krampus, yeti, zombie, orc, goblin, skeleton warrior) were looked at and left out. The monsters come
  with a walk and a run only, so their idle is made here: the middle of the walk, breathing.
- Every item records its source, page, authors and licence. `tests/library/test_props.py` refuses an item that is not CC0.

## Scope

1. `library/props.json`: the list, with each file's address, size and sha256. Written by `scripts/library_props.py`.
2. `library/props.py`: `props()`, `fetch()`, `path()`. Files come on demand, are checked, and are kept per computer.
3. A **Model** node (`library_model`): textured geometry by name, with detail (1k, 2k, 4k), move, turn, scale, tint, and for animals
   the motion, its speed and offset. A scene stores the name, so it opens anywhere; a missing download says so on the node.
4. Library rows under Models by group, a picture each, placing by click, drag or `library_place` in one undo step.
5. Listed in `components.toml` and `docs/COMPONENTS.md`.

## Blender's settings for the same thing (Asset Browser, Append, glTF import)

| Blender | Here |
| --- | --- |
| Catalogs, tags, search, preview, author, licence, description | groups, tags, search, picture, authors, licence, description |
| Drag into the scene, snapped to the surface under the pointer | same (the Library's drop point) |
| Location, rotation, scale | on the node, and with the handles |
| Link, append, append and reuse data | the node links by name; copies share one mesh in memory (Scatter Things too) |
| Principled surface: colour, metal, roughness, normal, transmission, IOR, specular, coat, emission, alpha | same |
| Pick an action, its speed and offset | motion, speed, offset |
| Edit the mesh after appending | geometry nodes work on the output |
| Pose an armature by hand | not here: the motions the file has. Listed as a gap |
| Own asset libraries | the Library's own saved items, already there |

## Out of scope

Posing or retargeting these rigs, breakable versions, textured colours in the Solid view (it shows one colour per material, as for any
look today), and file textures for File Geometry.

## Acceptance

- Each item has CC0, a source page, authors, a true size, a picture, and a sha256 for every file.
- Placing works offline once fetched, is one undo step, stands on the drop point, and a scene saved with it loads and renders.
- A wrong or cut-off download is refused and leaves nothing behind.
- One prop per kind of material (plain, metal, glass, cut-out, glowing) rendered and compared with Cycles.
- An animal walks and idles; a frame cooks fast enough to play.
- Arc sees real app pictures before it merges.
