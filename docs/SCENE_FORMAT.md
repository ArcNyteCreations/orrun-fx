# Scene format and node versions

Two promises from [UPGRADE_PATH.md](UPGRADE_PATH.md): **old scenes always open**, and **nodes are versioned,
not changed**.

## Scene files

Every `.orrun` file starts with its format:

```json
{"format": {"name": "orrun-scene", "version": 1, "app": "0.4.0"}, "settings": {...}, "graph": {...}}
```

- Loading runs every migration step from the file's version up to the current one (`scene/fileformat.py`,
  `MIGRATIONS`). Files saved before versions existed are format 0. `load_scene` reports the steps it ran
  under `upgraded`; the file on disk is only rewritten when you save.
- A file from a newer build is refused with "update Orrun FX", never half read.
- **Changing the format:** bump `FORMAT_VERSION`, add `MIGRATIONS[old] = (what, step)` where `step` turns a
  version `old` dict into version `old + 1` (plain data; do not call app code that may change later). No test opens
  files of older versions (owner 2026-12-25), so a mistake in a step shows only when someone opens such a file.

| Format | Change |
| --- | --- |
| 0 | Files before versions (up to Dec 2026) |
| 1 | `format` header; every node stores its type `version` |
| 2 | `settings.sleep` (still parts sleep, [SPARSE_SOLVERS.md](SPARSE_SOLVERS.md)); older files load with it off |
| 3 | `characters[].blend`: in-betweens blend the joints' degrees of freedom and stay inside the body's limits (`"limits"`); older files load with `"euler"` (each Euler angle on its own, as they played) |
| 4 | `characters[].blend` may be `"channels"`: each joint goes between the keys that name it (a limb retimed on its own; a character turns into it on its first limb edit, every key naming every joint); `characters[].muscles` (hand-keyed muscle activations, `[[time s, 0..1, interpolation]]` per muscle) and `characters[].activation` (`"keys"` or `"motion"`: effort worked out from the motion). Older files keep their blend, no muscle keys and `"keys"`, so they play as they were saved |
| 5 | `characters[].keys[].root` may be `[x, y, z, yaw degrees]`: where the key puts the whole skeleton on top of `position` (an imported motion capture walks and turns; straight lines between keys that have one, held outside them). Older keys have none, so the body stays at `position` as it was saved |
| 6 | `gas_domains[].advection`: `"conservative"` (smoke, heat and fuel keep their mass) or `"maccormack"`; older files load with `"maccormack"`, so their gas bakes as it was saved. Gas Domain and Pyro Preset nodes are version 2 (version 1 keeps MacCormack) |
| 7 | `graph.boxes` (network boxes: `id`, `title`, `nodes`, `rect` [x, y, w, h], `colour`, `folded`), `graph.notes` (sticky notes: `id`, `text`, `rect`, `colour`) and `graph.links[].via` (reroute dots, [[x, y], ...]); drawing aids that never cook, so older files load unchanged ([NODE_GRAPH.md](NODE_GRAPH.md), "Editing") |
| 8 | Subnets (node networks N3, [NODE_GRAPH.md](NODE_GRAPH.md#networks-subnets-and-help)): `graph.nets` (`{id: {label, pos, net?, params?, asset?}}`) and a node's optional `net`, the subnet it lives in. Cooking ignores both. Older files have none: every node stays at the top level |
| 9 | `bricks`: brick objects (`[{"name", "store": "sha256:<hex>"}]`, [BRICK_EDITS.md](BRICK_EDITS.md)); their stores are saved beside the file in `<file>.bricks/` by content hash, never inline. Older files have none |
| 10 | `mpm_domains` and `mpm_bodies`: sand, snow, mud and jelly for the MPM solver ([MPM.md](MPM.md)). Older files have none |
| 11 | `gas_domains[].engine`: `simkit` (Slang on Vulkan, the default) or `warp`. Older files get `warp`, the engine they were made with, until their Gas Domain node is upgraded to version 3 ([PYRO.md](PYRO.md)). Gone since format 47 |
| 12 | `render`: final render settings (`width`, `height`, `spp`, `denoise`, `spectral`, `max_bounces`, `seed`, `output`, `camera`; [RENDERING.md](RENDERING.md)). Never part of the simulation. Older files get the defaults |
| 13 | `compose` (layers, references, payloads; the file then holds only its own opinions) and `bricks[].frames` (a store per frame); [COMPOSITION.md](COMPOSITION.md). Older files have neither: each is one flat layer |
| 14 | `render.motion_blur`, `render.shutter` (open time in frames, centred on the frame), `render.view` (AgX, Standard, ACES 2.0, Raw) and `render.display` (sRGB, Display P3): motion blur and OpenColorIO colour for final renders and the Rendered view ([RENDERING.md](RENDERING.md)). Older files get motion blur off and AgX on sRGB, the look they had |
| 15 | `liquid_bodies`: water for the FLIP liquid solver (Water and Liquid Solver nodes, [LIQUID.md](LIQUID.md)); no domain box. Older files have none (their SPH `fluids` stay as they were) |
| 16 | `render.noise_threshold`, `render.min_samples` (adaptive sampling), `render.time_limit` (seconds) and `render.clamp_direct`, `render.clamp_indirect`: Cycles' sampling and clamping settings for final renders ([RENDERING.md](RENDERING.md)). Older files get them off, the picture they had |
| 17 | `graph.props`: each object's small settings (relations, sets, instancing, motion paths, delta transform and locks, visibility and ray visibility, viewport display, custom properties), stored only where changed from the default (`scene/object_props.py`, [UI_DESIGN.md](UI_DESIGN.md) Lens trays). Older files have none: every setting at its default |
| 18 | `settings.cloth_groups` (the cloth solver is picked per contact group, [CLOTH.md](CLOTH.md)), `pin` and `group` on garments, straps and hardware. Older files get `cloth_groups` off: the scene-wide `cloth_backend` decides, as saved |
| 19 | `lighting`: the shot's lights, world, sweep, fog and exposure as a Look dict ([plans/lighting.md](plans/lighting.md)). Older files have none: they render with the viewport studio, as saved |
| 20 | `settings.cloth_unified`: the unified cloth solver takes the contact groups "auto" gave VBD ([CLOTH.md](CLOTH.md)). Older files get it off: those groups stay on VBD, as saved |
| 21 | Character animation is frame channels: `characters[].channels` (`{"<joint>.rx": keys, "root.x": keys, "muscle:<name>": keys}`, frames at `characters[].fps`) and an optional scene-level `anim` store ([ANIMATION.md](ANIMATION.md), [plans/rig-foundation.md](plans/rig-foundation.md)). Older files' `keys` (seconds) and `muscles` become channels at the scene fps; every pose plays back the same |
| 22 | `matches`: matched points between two body files ([plans/match-points.md](plans/match-points.md)). Older files have none |
| 23 | `graph.library`: which library asset and version each placed object came from ([LIBRARY.md](LIBRARY.md)): `{node or object name: {id, name, version}}`. Older files have none |
| 24 | `settings.sims_together`: sand, snow, mud, jelly, water, smoke, bodies and cloth act on each other both ways; `sim_scene` holds a Sim Scene node's switches ([COUPLING_SIMS.md](COUPLING_SIMS.md)). Older files get it off: there they pass through each other, as saved. `settings.rigid_engine` (gone in format 47). `settings.hair_engine`: `slang` or `warp`, likewise. Sand in a tank lies on sealed walls in new scenes only |
| 25 | `weathers[]`: clouds, rain, snow and wet ground, at most one per scene ([WEATHER.md](WEATHER.md)). Older files get none |
| 26 | `characters[].tier` may be `"tissue"`: simulated muscle, fat and skin, with its settings in `flesh` ([FLESH.md](FLESH.md)). Older files have no such character: their tiers play as saved |
| 27 | `render.glare`, `glare_size`, `glare_streaks`, `glare_angle`: glare on the finished picture ([RENDERING.md](RENDERING.md)). Older files have it off |
| 28 | Characters get `layers` (over their own channels), `contacts` (spans a joint is held or free) and `live` (spans between keys worked out as they play), all in the character's frames; a key can carry a breakdown mark ([ANIMATION.md](ANIMATION.md)). Older files have none and play the same; a scene-level layer aimed at a character stays unused, as before |
| 29 | `settings.cloth_unified_hung`: the unified cloth solver also takes groups where a free piece of hardware hangs on the cloth ([CLOTH.md](CLOTH.md)). Older files get it off: those groups stay on VBD, as saved. A file that names the unified solver itself (`cloth_backend` or `pin`) gets the corrected motion: there the buckles bounced (a bug fix, no switch) |
| 30 | Value, text and material nodes and their wires ([VALUES.md](VALUES.md)); `graph.view`: the render camera, kept only while a node of the graph reads it. Older files have none |
| 31 | `forces`: force objects ([FORCES.md](FORCES.md)). Older files have none |
| 32 | `settings.open_water`: the sea's full water places itself round the things in it, nothing solid lies at sea level, and water takes the faster pressure solve ([LIQUID.md](LIQUID.md) "Open water"). `ocean_reach` and `whitecaps` on Water, and `flow`, `flow_rate`, `roughness` and `map_cell` for rivers; the waves' shape (`ocean_height`, `ocean_chop` ...), foam, step and surface settings. Older files get it off: the Water's box is the piece of sea simulated, on the ground at z = 0, as saved, with round waves (`ocean_chop` 0) and no limit on steps (`most_steps` 0) |
| 33 | Cameras ([CAMERAS.md](CAMERAS.md)): camera nodes and wires, `render.active_camera` (the Camera node in use), `render.options` and `render.viewing` (only what differs from the defaults), a render camera's `lens`. Renders now obey the object settings that decide which rays see an object, holdout, shadow catcher and "in renders"; older files stored those while nothing read them, so they are cleared on opening and the shot renders as it did |
| 34 | `settings.tight_beds`: sand cannot creep out at a tank's corners, and an empty cell inside wet sand is not taken for air. Older files get it off: their sand lies as it was saved |
| 35 | `flow` "inflow" and "outflow" on Water: taps, hoses and drains ([LIQUID.md](LIQUID.md)), with `on`, `model`, `rotation`, `attach_to`, `litres`, `speed`, `push_out`, `inherit`, `spread`, `grow`, `skin` and `least_steps`, and the shapes "cylinder" and "model". Older files have none of them; an older build would read a tap as a river, so it must refuse the file |
| 36 | `graph.objects` ([SCENE_OBJECTS.md](SCENE_OBJECTS.md)): several shapes in the scene at once, each with a name, a look (material, colour, roughness, metal), eyes for the view and the render, and Collides. `solid` on field colliders, `rotation` on rigid boxes, `stiffness` on cloth panels, `floor` in the render options, and `random_turn`, `random_size`, `seed` and `point_size` on Copies on Points. Older files have none of them: they show the one node they showed, their fabrics bend as they did, and their floor stays |
| 37 | People ([PEOPLE.md](PEOPLE.md)): `characters[].speech` (the lines a character says: name, sound file, start frame, volume, text), `characters[].hairstyle` (a style and its numbers) and `face:` channels in `channels` and `layers`. Older files have none |
| 38 | `lighting.night`: moons, stars and the milky band ([plans/night-sky-and-move.md](plans/night-sky-and-move.md)), and the Move nodes ([MOVE.md](MOVE.md)). Older files have none of them, and keep the lamps they were lit with |
| 39 | Attaching and groups ([ATTACH.md](ATTACH.md)): the object settings `parent`, `parent_type`, `parent_part`, `parent_takes`, `parent_inverse`, `parent_later`, `sets` and `selectable`, also for shapes, cameras and lamps (`light:<name>`), and `graph.sets` (what a group has itself). Older files stored a parent, sets and selectable while nothing read them: those are cleared, so an old shot stays as it was |
| 40 | Ready outfits ([PEOPLE.md](PEOPLE.md)): `characters[].outfit` (an outfit's name and the choices made: colours, fabrics, fit, pieces changed or left out), and in `characters[].hairstyle` more styles, `curl`, `beard`, `beard_length` and `brows`. Older files have none |
| 41 | Motion clean-up ([plan](plans/motion-cleanup.md)): `curves` on a node (`{channel: {extrapolation, modifiers}}`, beside its `anim` keys) and the same two on rig pose channels; new modifiers `smooth`, `lag`, `spring`, `limits`, `envelope`, `function`, `generator`, `stepped`; the object setting `constraints` (look at, follow path, lag); `sounds` of the scene. Older files have none |
| 42 | Painted areas ([TERRAIN.md](TERRAIN.md)): the `area` mark in a My Map node and the Terrain Snow and Terrain Cover nodes; sand, snow and mud of any shape or poured from it ([MPM.md](MPM.md)): `mpm_bodies[].flow`, `model`, `rotation`, `on`, `start`, `lasts`, `litres`, `speed`, `push_out`, `inherit`, `spread`, `uneven`, `anim`; cloth that tears ([CLOTH.md](CLOTH.md)): `tear` and `cut_by` of garments and straps; smoke from any shape, aimed and with trails ([PYRO.md](PYRO.md)): the new `gas_sources[]` settings and the Pyro Preset's `aim`, `blast`, `blast_spread`, `trails`; cracks drawn on breakables ([DESTRUCTION.md](DESTRUCTION.md)): `breakables[].cracks`, and the Hits and Burst from Hits nodes. Older files have none |
| 45 | What a lamp has on it ([RENDERING.md](RENDERING.md)): in `lighting.lights[]` `gel`, `pattern` and its numbers, `flap_*`, `ies`, `roll`, `diffuse`, `glossy`, `transmission`, `visible_camera` and `portal`, each written only when changed, and `lighting.blockers`. `cast_shadow`, stored before but read by nothing, now works in renders, so it is turned back on in older files: they are lit as they were |
| 46 | Saved views: `views[]`, each `name`, `target` [m], `distance` [m], `yaw`, `pitch` and `fov` (radians). Older files have none (43 and 44 were never used) |
| 47 | `settings.rigid_engine`, `settings.hair_engine` and `gas_domains[].engine` are gone, with the old Newton rigid engine and the Warp hair and smoke engines: rigid bodies, breakables, hair and smoke of every file run on the one solver each has ([DESTRUCTION.md](DESTRUCTION.md), [HAIR.md](HAIR.md), [PYRO.md](PYRO.md)). A shot made with an old engine can move differently when it is simulated again. Flame vorticity and `push_out`, which the Warp smoke engine ignored, are set to 0 on the domains it ran |
| 51 | Plate armor ([ARMOR.md](ARMOR.md)): `characters[].armor` (a ready armor's name and the choices made: metals, finishes, shapes, pieces changed or left out). Older files have none. 48 to 50 were never used |
| 52 | The old particle fluid (SPH) is gone: `fluids` and the Fluid Block and Fluid Solver nodes. Coupling rules that name `fluid` name `liquid` (those that say what the Water does by itself are left out). A fluid beside a sea, a river or another metal cannot share their solver: its node stays, bypassed. Set Density and Objects to Points take Water from version 2 on; an old fluid's are moved to it. Each fluid of an older file becomes Water in the same place with the same detail (`liquid_bodies[]`, cell size twice its particle spacing), Liquid From Points becomes `liquid_bodies[].flow` `drops` with its rows in `drops`, and Hardens as and its heat settings are the Water's ([LIQUID.md](LIQUID.md)). A shot moves differently when it is simulated again (48 to 51 are held for builds of the same day) |
| 53 | Sewn outfits on people ([CLOTH.md](CLOTH.md) "Sewn clothes on your people"): `characters[].arm_room` (how far the arms are held from the body), `outfits` (who wears which pieces, what they were cut from, the draped shapes a shot starts with, and how the body was pressed in under them), `body_guides` (guides of your own to lay pattern pieces on), and how final renders draw a garment: `solidify`, `solid_thickness`, `solid_offset`, `solid_rim`, `subdivisions`, `render_stitches`, `quilt`, `bindings`, `rings`; and `closures` (buttons and zippers that open during the shot) with their `interfacing`. Garments of older files keep the plain sheet they were rendered with (`solidify` and `render_stitches` off, `subdivisions` 0). |

## Node versions

Every node stores the version of its type it was made with (`"version": 1`). A node keeps cooking with that
version's code even after a newer one ships, so an old shot looks the same when it is reopened.

- **Changing how a node behaves:** never edit the shipped cook function. Register the same name again with
  `version=N + 1` and `upgrade=lambda params: new_params` (`@node(..., version=2, upgrade=...)`), and keep the
  old one registered. New nodes get the newest version.
- An older node shows an amber `v1` badge in the node editor and an **Upgrade** button in Properties. Upgrading
  runs each version's `upgrade` in turn, keeps keyframes and expressions on parameters that still exist, and is
  one undo step. Agents use `upgrade_node(node)`; `get_node` and `describe_graph` give `version` and
  `latest_version`, and `load_scene` lists `outdated_nodes`.
- A node whose version is newer than this build knows is refused with "update Orrun FX".
- Small additions that keep behaviour (a new parameter whose default changes nothing) do not need a new
  version: list the parameter in `ADDED_PARAMS` in `core/nodegraph.py` so old files fill in the default.
- `tests/core/test_node_contract.py` holds every shipped node type and version to its record in
  `tests/data/node_contract.json` (parameters with defaults, sockets): a changed default, a removed parameter or
  socket, or a new parameter missing from `ADDED_PARAMS` fails. After adding a type, a version or an
  `ADDED_PARAMS` entry, record it with `ORRUNFX_UPDATE_NODE_CONTRACT=1 pytest tests/core/test_node_contract.py`
  (it writes new entries only; a changed shipped entry still fails).
- Node version changes that are not format steps: **MPM Body 2** (Dec 2026) offers `powder_snow` and
  `packed_snow` (cohesive Cam-Clay, docs/MPM.md "Snow") in place of `snow`. Version 1 keeps cooking Stomakhin's
  snow; upgrading turns `snow` into `packed_snow` and resets Hardening to the preset (its meaning changed).
- **Pyro Preset 4** (Dec 2026) makes small flames (candle, torch, any fire scaled down) bright enough to see, through
  Gas Domain's new `flame_brightness` (in `ADDED_PARAMS`, default 1). Version 3 keeps its dim ones; the sim is the same.
- **Gas Domain and MPM Domain without a box** (Dec 2026, owner decision before any user scenes existed): both
  domains changed in place, not as a new version. Their `lo`/`hi` now mark where the sim starts, and only sides
  set closed are walls; smoke, sand, mud and snow spread past the rest. New parameters `pad` and `max_tiles` (gas),
  and `kill_below` and `max_blocks` (MPM), are in `ADDED_PARAMS`. Old files open, but their sims are open from then on.
  `tests/data/scenes/open-smoke-and-sand.orrun` holds the new behaviour (plan docs/plans/sims-cache-boxless.md).
