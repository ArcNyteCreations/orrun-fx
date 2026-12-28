# The Library

One window for everything reusable, with pictures: what Orrastra ships (lighting, smoke, fire and weather, moving clouds, terrains, rocks, scenes,
smart materials), the free materials of Poly Haven and ambientCG, skies, node assets, and what you saved.

## In the app

- Open it with **Library** on the bottom arm, `Ctrl+Shift+L`, or Add > Library. It is a drawer like the others: drag its
  edge to resize it, pin it to keep it beside the shot.
- **Find**: type words, or pick a kind on the left. Favourites, Recent and My library narrow it. Opening
  Materials, or typing three letters or more under All, also asks the free material sites.
- **Use**: drag an item into the shot and it stands where you drop it: on the shown field, on an object, or on the
  ground. A double-click or **Add** puts it on the ground in the middle of the view. Lighting and skies light the shot,
  materials paint the shown field, a scene opens (dragged
  in, it joins the open scene as a reference). Each is one undo step. A node asset lands in the node editor. A free material is downloaded first, at the size
  you pick.
- **Models** has furniture, household things, tools, food, lights, castle parts and more, all CC0, at their real size. The first time one is
  used it is downloaded, at the size of pictures you pick (1k, 2k or 4k for close-ups). It lands as a **Model** node with handles to move and
  turn it, its size, tint and detail, and for an animal its motion, speed and start. Wire it into Scatter Objects for many. A scene
  keeps the model's name; on a computer that lacks it, the node says so, and **Get missing models** in the
  Library (or `library_fetch`) downloads every model the scene needs. A damaged download is fetched again.
- **Save**: Save > Selected Objects takes the picked objects or nodes, what feeds them and the files they read. This
  Shot's Lighting, Whole Scene, Model File and Sky File save the rest. Model and sky files dropped on the Library are
  saved too. The picture is the view at that moment (model and sky files start without one); Retake Picture replaces it.
- **People and creatures** are saved whole: skin, eyes, clothes, hair, face shapes, wrinkles and rig. Placed in another scene they are ready at
  once; nothing is converted again. A part of the skin that is missing on disk is named when you save.
- **Versions**: saving under a name you used before makes the next version. What is already in a scene never changes to
  a newer one. The card at the bottom has the versions, when there are several, and how often the open scene uses the
  asset; right-click > Find Uses in a Folder looks through saved scenes.
- **Right-click** an item for Rename, Details, Retake Picture, Export a Bundle, Show in Folder and Remove. Removed assets
  go to the library's trash: Undo is beside the message, and the "···" menu lists the trash. A scene that reads a removed
  asset's files (a sky, a model) misses them until it is restored.

## Sharing

- **A bundle** (`.orrunlib`) is one file with everything an asset needs. "···" > Bring in a Bundle adds it. Every file is
  checked against the list inside; a changed one is refused and nothing is added.
- **A library folder** on a shared drive: "···" > Add a Library Folder. It is read-only here, so nobody changes it by
  accident; an agent can add it writable (`library_folders(add=..., writable=True)`).
- **Look reference only** marks something whose licence does not allow use. It can be looked at, never placed or put in a
  bundle.

## Where things are

Your library is `%LOCALAPPDATA%\Orrastra\library` on Windows and `~/.local/share/orrastra/library` on Linux
(`ORRUNFX_LIBRARY_DIR` moves it). Each asset is a folder: `asset.json` and `v1`, `v2`, ... which never change once
written. The index beside them is only a cache and is made again when it is missing.

Node assets keep their own files and rules ([ASSETS.md](ASSETS.md)); the Library lists them. The paint shelf and the
downloaded free materials also stay where they were.

## For agents

`library_search`, `library_info`, `library_place`, `library_save`, `library_edit`, `library_remove`, `library_restore`,
`library_export`, `library_import`, `library_folders`, `library_uses`, `library_fetch`.

## For contributors

- A ready-made kind of thing joins with one listing function in `src/orrunfx/library/sources.py` (`SOURCES`) and a branch in
  `library_place`. Nothing is copied into a second store.
- Ready-made models are `src/orrunfx/library/props.json`, written by `scripts/library_props.py`: add a line there and run it. Only CC0,
  and only what looks real.
- Pictures of the built-in presets are `src/orrunfx/library/pictures/<prefix>/<key>.jpg` (the parts of its ref, `light:portrait`), made by
  `scripts/library_pictures.py`. Run it after adding a preset.
