# Scene format and node versions

A scene saved since format 67 (the build of December 29, 2026) opens in every later build (owner 2026-12-29). There is
still one of each node, the current one: what replaces something takes its place at once, and scenes are converted to it.

## Scene files

Every `.orrun` file starts with its format:

```json
{"format": {"name": "orrun-scene", "version": 56, "app": "0.4.0"}, "settings": {...}, "graph": {...}}
```

- `scene/fileformat.py` checks it. A file of an earlier format is brought up to this one as it is read, step by step
  (`scene/upgrade.py`). One from before format 67, or from a newer build, is refused with a message that says so, never
  half read. A file without the header is read as the current format: scenes written by hand or by an agent.
- Opening changes nothing on disk. The first save over a scene of an earlier format keeps the old file beside it, named by
  its format: `shot.orrun67`. The build that saved it still opens it, once it has a name that ends in `.orrun` again and the
  `.bricks` folder beside it is copied under that name.

### Scenes keep opening

**Changing the format:** change it, bump `FORMAT_VERSION`, add a row below, and add `STEPS[<the version before>]` to
`scene/upgrade.py`. Steps run one after another, so each converts one version to the next and is never changed later.

- Only additions: `Step()`. If a new setting's default changes how an older scene looks or plays, `change` writes the value
  that keeps it as it was.
- `settings={"field_box": {"extent": "size", "shine": None}}` renames or drops a node's settings, with their keys, expressions,
  what other expressions read with `ch()`, and what subnets and node assets show of them.
- `sockets={"field_box": {"shape": "field"}}` and `types={"field_ball": "field_sphere"}` rename inputs, outputs and nodes.
- `change=function` does the rest on the scene's dict: move a value to its new place, turn a removed node into what replaced
  it. It may be given a part of a scene (a layer, a library item), so it touches only what is there, and it imports nothing of the app.
- A layer's change to something that is gone (a reference that was removed) can't be converted yet: it is kept with its
  format (`$format`) and converted when what it changes is back.
- Layers, autosaves, the scene kept with a bake, node assets, library items, setting presets, outfit files and the frames of
  Bake nodes go through the same steps.

**The check.** `tests/data/scenes/saved/shape.jsonl` lists what a scene can hold. `tests/scene/test_saved_scenes.py` fails when
the code no longer matches it. After adding something, run `python tests/orrunfx_saved.py` to write it down. It refuses
when something was taken away without a new format; with one, it notes what went in `gone.jsonl`, and the test then converts
scenes that hold it. `67.zip` and `67-people.zip` (characters, with their packages) hold scenes that build saved, and every later build opens them. The check can't see everything:
the text inside a setting (parts, rigs, terrain layers), lists of names (outfits, plants) and what a setting does are up to
whoever changes them.

**Files beside a scene** have versions of their own: brick stores, characters, faces, stone patterns, outfits, stories. A new
version of one keeps reading those of December 29, 2026 (the `files` row of `shape.jsonl`).

The table says when each part came in. A later row may take away what an earlier one added.

| Format | Change |
| --- | --- |
| 1 | `format` header; every node stores its type `version` |
| 2 | `settings.sleep` (still parts sleep, [SPARSE_SOLVERS.md](SPARSE_SOLVERS.md)) |
| 3 | `characters[].blend`: in-betweens blend the joints' degrees of freedom and stay inside the body's limits (`"limits"`) |
| 4 | `characters[].blend` may be `"channels"`: each joint goes between the keys that name it (a limb retimed on its own; a character turns into it on its first limb edit, every key naming every joint); `characters[].muscles` (hand-keyed muscle activations, `[[time s, 0..1, interpolation]]` per muscle) and `characters[].activation` (`"keys"` or `"motion"`: effort worked out from the motion) |
| 5 | `characters[].keys[].root` may be `[x, y, z, yaw degrees]`: where the key puts the whole skeleton on top of `position` (an imported motion capture walks and turns; straight lines between keys that have one, held outside them). |
| 6 | `gas_domains[].advection`: `"conservative"` (smoke, heat and fuel keep their mass) or `"maccormack"` |
| 7 | `graph.boxes` (network boxes: `id`, `title`, `nodes`, `rect` [x, y, w, h], `colour`, `folded`), `graph.notes` (sticky notes: `id`, `text`, `rect`, `colour`) and `graph.links[].via` (reroute dots, [[x, y], ...]); drawing aids that never cook, so |
| 8 | Subnets (node networks N3, [NODE_GRAPH.md](NODE_GRAPH.md#networks-subnets-and-help)): `graph.nets` (`{id: {label, pos, net?, params?, asset?}}`) and a node's optional `net`, the subnet it lives in. Cooking ignores both |
| 9 | `bricks`: brick objects (`[{"name", "store": "sha256:<hex>"}]`, [BRICK_EDITS.md](BRICK_EDITS.md)); their stores are saved beside the file in `<file>.bricks/` by content hash, never inline |
| 10 | `mpm_domains` and `mpm_bodies`: sand, snow, mud and jelly for the MPM solver ([MPM.md](MPM.md)) |
| 11 | `gas_domains[].engine`: `simkit` (Slang on Vulkan, the default) or `warp`. Gone since format 47 |
| 12 | `render`: final render settings (`width`, `height`, `spp`, `denoise`, `spectral`, `max_bounces`, `seed`, `output`, `camera`; [RENDERING.md](RENDERING.md)). Never part of the simulation |
| 13 | `compose` (layers, references, payloads; the file then holds only its own opinions) and `bricks[].frames` (a store per frame); [COMPOSITION.md](COMPOSITION.md) |
| 14 | `render.motion_blur`, `render.shutter` (open time in frames, centred on the frame), `render.view` (AgX, Standard, ACES 2.0, Raw) and `render.display` (sRGB, Display P3): motion blur and OpenColorIO colour for final renders and the Rendered view ([RENDERING.md](RENDERING.md)) |
| 15 | `liquid_bodies`: water for the FLIP liquid solver (Water and Liquid Solver nodes, [LIQUID.md](LIQUID.md)); no domain box |
| 16 | `render.noise_threshold`, `render.min_samples` (adaptive sampling), `render.time_limit` (seconds) and `render.clamp_direct`, `render.clamp_indirect`: Cycles' sampling and clamping settings for final renders ([RENDERING.md](RENDERING.md)) |
| 17 | `graph.props`: each object's small settings (relations, sets, instancing, motion paths, delta transform and locks, visibility and ray visibility, viewport display, custom properties), stored only where changed from the default (`scene/object_props.py`, [UI_DESIGN.md](UI_DESIGN.md) Lens trays) |
| 18 | `settings.cloth_groups` (the cloth solver is picked per contact group, [CLOTH.md](CLOTH.md)), `pin` and `group` on garments, straps and hardware |
| 19 | `lighting`: the shot's lights, world, sweep, fog and exposure as a Look dict ([plans/lighting.md](plans/lighting.md)) |
| 20 | `settings.cloth_unified`: the unified cloth solver takes the contact groups "auto" gave VBD ([CLOTH.md](CLOTH.md)) |
| 21 | Character animation is frame channels: `characters[].channels` (`{"<joint>.rx": keys, "root.x": keys, "muscle:<name>": keys}`, frames at `characters[].fps`) and an optional scene-level `anim` store ([ANIMATION.md](ANIMATION.md), [plans/rig-foundation.md](plans/rig-foundation.md)) |
| 22 | `matches`: matched points between two body files ([plans/match-points.md](plans/match-points.md)) |
| 23 | `graph.library`: which library asset and version each placed object came from ([LIBRARY.md](LIBRARY.md)): `{node or object name: {id, name, version}}` |
| 24 | `settings.sims_together`: sand, snow, mud, jelly, water, smoke, bodies and cloth act on each other both ways; `sim_scene` holds a Sim Scene node's switches ([COUPLING_SIMS.md](COUPLING_SIMS.md)). `settings.rigid_engine` (gone in format 47). `settings.hair_engine`: `slang` or `warp`, likewise. Sand in a tank lies on sealed walls in new scenes only |
| 25 | `weathers[]`: clouds, rain, snow and wet ground, at most one per scene ([WEATHER.md](WEATHER.md)) |
| 26 | `characters[].tier` may be `"tissue"`: simulated muscle, fat and skin, with its settings in `flesh` ([FLESH.md](FLESH.md)) |
| 27 | `render.glare`, `glare_size`, `glare_streaks`, `glare_angle`: glare on the finished picture ([RENDERING.md](RENDERING.md)) |
| 28 | Characters get `layers` (over their own channels), `contacts` (spans a joint is held or free) and `live` (spans between keys worked out as they play), all in the character's frames; a key can carry a breakdown mark ([ANIMATION.md](ANIMATION.md)) |
| 29 | `settings.cloth_unified_hung`: the unified cloth solver also takes groups where a free piece of hardware hangs on the cloth ([CLOTH.md](CLOTH.md)). A file that names the unified solver itself (`cloth_backend` or `pin`) gets the corrected motion: there the buckles bounced (a bug fix, no switch) |
| 30 | Value, text and material nodes and their wires ([VALUES.md](VALUES.md)); `graph.view`: the render camera, kept only while a node of the graph reads it |
| 31 | `forces`: force objects ([FORCES.md](FORCES.md)) |
| 32 | `settings.open_water`: the sea's full water places itself round the things in it, nothing solid lies at sea level, and water takes the faster pressure solve ([LIQUID.md](LIQUID.md) "Open water"). `ocean_reach` and `whitecaps` on Water, and `flow`, `flow_rate`, `roughness` and `map_cell` for rivers; the waves' shape (`ocean_height`, `ocean_chop` ...), foam, step and surface settings |
| 33 | Cameras ([CAMERAS.md](CAMERAS.md)): camera nodes and wires, `render.active_camera` (the Camera node in use), `render.options` and `render.viewing` (only what differs from the defaults), a render camera's `lens`. Renders now obey the object settings that decide which rays see an object, holdout, shadow catcher and "in renders" |
| 34 | `settings.tight_beds`: sand cannot creep out at a tank's corners, and an empty cell inside wet sand is not taken for air |
| 35 | `flow` "inflow" and "outflow" on Water: taps, hoses and drains ([LIQUID.md](LIQUID.md)), with `on`, `model`, `rotation`, `attach_to`, `litres`, `speed`, `push_out`, `inherit`, `spread`, `grow`, `skin` and `least_steps`, and the shapes "cylinder" and "model" |
| 36 | `graph.objects` ([SCENE_OBJECTS.md](SCENE_OBJECTS.md)): several shapes in the scene at once, each with a name, a look (material, colour, roughness, metal), eyes for the view and the render, and Collides. `solid` on field colliders, `rotation` on rigid boxes, `stiffness` on cloth panels, `floor` in the render options, and `random_turn`, `random_size`, `seed` and `point_size` on Instance on Points |
| 37 | People ([PEOPLE.md](PEOPLE.md)): `characters[].speech` (the lines a character says: name, sound file, start frame, volume, text), `characters[].hairstyle` (a style and its numbers) and `face:` channels in `channels` and `layers` |
| 38 | `lighting.night`: moons, stars and the milky band ([plans/night-sky-and-move.md](plans/night-sky-and-move.md)), and the Move nodes ([MOVE.md](MOVE.md)) |
| 39 | Attaching and groups ([ATTACH.md](ATTACH.md)): the object settings `parent`, `parent_type`, `parent_part`, `parent_takes`, `parent_inverse`, `parent_later`, `sets` and `selectable`, also for shapes, cameras and lamps (`light:<name>`), and `graph.sets` (what a group has itself) |
| 40 | Ready outfits ([PEOPLE.md](PEOPLE.md)): `characters[].outfit` (an outfit's name and the choices made: colours, fabrics, fit, pieces changed or left out), and in `characters[].hairstyle` more styles, `curl`, `beard`, `beard_length` and `brows` |
| 41 | Motion clean-up ([plan](plans/motion-cleanup.md)): `curves` on a node (`{channel: {extrapolation, modifiers}}`, beside its `anim` keys) and the same two on rig pose channels; new modifiers `smooth`, `lag`, `spring`, `limits`, `envelope`, `function`, `generator`, `stepped`; the object setting `constraints` (look at, follow path, lag); `sounds` of the scene |
| 42 | Painted areas ([TERRAIN.md](TERRAIN.md)): the `area` mark in a Paint Map node and the Terrain Snow and Terrain Cover nodes; sand, snow and mud of any shape or poured from it ([MPM.md](MPM.md)): `mpm_bodies[].flow`, `model`, `rotation`, `on`, `start`, `lasts`, `litres`, `speed`, `push_out`, `inherit`, `spread`, `uneven`, `anim`; cloth that tears ([CLOTH.md](CLOTH.md)): `tear` and `cut_by` of garments and straps; smoke from any shape, aimed and with trails ([PYRO.md](PYRO.md)): the new `gas_sources[]` settings and the Pyro Preset's `aim`, `blast`, `blast_spread`, `trails`; cracks drawn on breakables ([DESTRUCTION.md](DESTRUCTION.md)): `breakables[].cracks`, and the Hits and Particle Burst on Hit nodes |
| 45 | What a lamp has on it ([RENDERING.md](RENDERING.md)): in `lighting.lights[]` `gel`, `pattern` and its numbers, `flap_*`, `ies`, `roll`, `diffuse`, `glossy`, `transmission`, `visible_camera` and `portal`, each written only when changed, and `lighting.blockers`. `cast_shadow`, stored before but read by nothing, now works in renders, so it is turned back on in |
| 46 | Saved views: `views[]`, each `name`, `target` [m], `distance` [m], `yaw`, `pitch` and `fov` (radians) |
| 47 | `settings.rigid_engine`, `settings.hair_engine` and `gas_domains[].engine` are gone, with the old Newton rigid engine and the Warp hair and smoke engines: rigid bodies, breakables, hair and smoke of every file run on the one solver each has ([DESTRUCTION.md](DESTRUCTION.md), [HAIR.md](HAIR.md), [PYRO.md](PYRO.md)). A shot made with an old engine can move differently when it is simulated again. Flame vorticity and `push_out`, which the Warp smoke engine ignored, are set to 0 on the domains it ran |
| 51 | Plate armor ([ARMOR.md](ARMOR.md)): `characters[].armor` (a ready armor's name and the choices made: metals, finishes, shapes, pieces changed or left out) |
| 52 | The old particle fluid (SPH) is gone: `fluids` and the Fluid Block and Fluid Solver nodes. Water is `liquid_bodies` |
| 54 | `characters[].output` is gone: a character is always drawn as its mesh, its splat skin was taken out. Its skin follows the skeleton, or is simulated flesh (`tier` "tissue"); the older skin and fat simulation is gone, and `flesh` settings of other tiers are dropped (53 was never used) |
| 55 | Only files of the build's own format open. Gone with the upgrades: the settings that kept older files playing as saved (`cloth_groups`, `cloth_unified`, `cloth_unified_hung`, `sims_together`, `open_water`, `tight_beds`), `gas_domains[].advection`, `node_layout`, the Euler `blend` of characters, paint kept as data in a Paint Surface node (`stack`), and every earlier version of a node |
| 56 | A character's rig (`characters[].limits`, `characters[].rig`), its controls' channels and bone constraints. `rig` holds only what was set: which hands and feet lead, `constraints`, `ik`, `groups`, `solo`, `weights`, `skin_shapes`, `drivers`, `creature`, `bones` (what a bone takes, bendy settings) and `curves` (runs of bones bent by points). Channels: `ik:`, `stretch:`, `breath:`, `constraint:`, `shape:`, `bendy:<joint>.<setting>`, `curve:<id>.<point>.<axis>`; see [POSING.md](POSING.md) |
| 57 | Terrain nodes in place: *Terrain Base* is *Terrain Land* with new settings (`size` in cells of the land itself, `gravel`, `floors`, `beds`, uneven rock and rain; `levels` and `thermal_iterations` are gone), *Terrain Detail Erode* is *Terrain Erosion* (`terrain_erode`), shapes and splines got `cover`, `levels` (heights) and `hard`; new are *Terrain Sculpt*, *River*, *Sea* and *Real Place* |
| 58 | Stones on skin and marble in it ([PATTERNS.md](PATTERNS.md)): `characters[].hide` (the pattern's name and the choices made: areas, sizes, copied stones, single stones changed, marble) |
| 59 | Moving wrinkles of imported faces: `characters[].wrinkles` (`strength`, `regions`, `curves`) |
| 60 | Building by parts ([PARTS.md](PARTS.md)): the `field_parts` node, whose `parts` holds panels, bolts, ribs and hinges; the bolt, rivet and hole plugs are gone |
| 62 | Sewn outfits on people ([CLOTH.md](CLOTH.md) "Sewn clothes on your people"): `characters[].arm_room` (how far the arms are held from the body), `outfits` (who wears which pieces, what they were cut from, the draped shapes a shot starts with, and how the body was pressed in under them), `body_guides` (guides of your own to lay pattern pieces on), and how final renders draw a garment: `solidify`, `solid_thickness`, `solid_offset`, `solid_rim`, `subdivisions`, `render_stitches`, `quilt`, `bindings`, `rings`; and `closures` (buttons and zippers that open during the shot) with their `interfacing`. |
| 63 | One cloth solver ([CLOTH.md](CLOTH.md)): `settings.cloth_backend` and the `pin` and `group` of garments, straps and hardware are gone |
| 64 | How the denoiser's guides are cleaned: render option `denoise_prefilter` (`accurate`, `fast`, `none`) |
| 65 | `settings.length_unit` (Scene > Units); a Transform node's `applied` and `origin` (Object > Apply and Set Origin) |
| 66 | Bolts and nails hold metal sheets ([DESTRUCTION.md](DESTRUCTION.md)): `joints[].diameter` |
| 67 | `settings.device` is gone: it chose where NVIDIA Warp ran, and nothing uses Warp any more |
| 68 | Extra samples for glass alone: render option `glass_samples` (0: off) |
| 69 | The scene's frame range: `settings.frame_start` and `settings.frame_end` (0: as long as its keys and simulation) |

## Node versions

- **Changing how a node behaves:** change it in place. Add, rename or remove settings freely, and update what makes the
  node (presets, commands, templates). A graph that leaves a setting out gets its default.
- Versions are for the assets a person makes (a subnet saved as a node, `core/assets.py`), which can change while
  scenes use them. A copy keeps the version it was made with. It then shows an amber `v1` badge in the node editor and an
  **Upgrade** button in Properties; upgrading keeps keyframes and expressions on parameters that still exist and is one
  undo step. Agents use `upgrade_node(node)`; `get_node` and `describe_graph` give `version` and `latest_version`, and
  `load_scene` lists `outdated_nodes`.
