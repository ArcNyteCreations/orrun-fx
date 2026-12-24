# Scene starters and light presets that look finished (one PR)

From the judges' notes of 2026-12-23 (points 8 and 9): a new scene is a blank grey floor, and four light presets (Sci-fi hangar, God
rays, Stormy, Stage beams) come out milky, with the subject lost.

## Goal

1. **Places.** Five finished scenes to start from, each made of ordinary nodes, lamps, fog and a camera, so every part can be
   changed: *Mountain morning*, *Cottage interior*, *Old ruin*, *Night by the lake*, *Cave*.
2. **Light presets.** The four presets keep their idea, but the subject stands out: darks are dark, the rim is bright, and the air
   between camera and subject is clear enough to see through.

## How

- `core/places.py` builds a place by the same commands a person's clicks send, and hands back its scene. Places join the simulation
  templates in `core.commands.PRESETS`, so New from Template, the start card, Ctrl+K, the Library (*Start scenes*), `new_scene` and
  code mode all have them. `describe_presets` says which group each one is in.
- Generic on purpose: no Orrun story scene. Parts other work is making (houses, props, night sky, animals) are not copied here; each
  place names the node to swap for them.
- Only what the app has or makes: no new downloads. *Ground textures* makes the ground better when it is installed.
- A **retuned light preset** changes what it lights from now on. A saved scene holds its lamps, not the preset's name alone, so
  old files look as they did.
- What made the four milky is thick fog between camera and subject. Thin fog clears it but loses the beams. Blender's answer is a
  lamp's *Volume Scatter* factor, which our lamps had as a setting and the final render left out. It works now
  (`orrunrender.scene.Lamp.volume`): a beam can light the air more than it lights things, and a fill light not at all.

Compared with Blender 5: it opens on a cube and has no finished scenes built in (its demo files are downloads), and no light
presets beyond a few studio HDRIs for the viewport. Nothing here does less. Its lamps also have Diffuse, Glossy and Transmission
factors; ours have those as on/off per lamp only, not in this change.

## Out of scope

The village and its houses, props and animals, moons (Star Sky is used as it is), new lamp kinds, glare in presets, colour moods, the
sun's Volume Scatter factor (the render says so when one is set), the stage UI, main window and keymap.

## Acceptance

1. Each place builds, passes `validate_scene`, saves and loads as the same scene, and holds no node in error.
2. Each has a shot camera, its own lighting and something displayed; the camera is not inside the ground.
3. Every place opens in the app like any template, and `new_scene` takes the usual options (`seed`, `device`).
4. In a render of the Library's plaster forms, each retuned preset has more contrast than before between the subject and what is
   behind it, and its darkest tenth is darker (numbers in *As built*).
5. The other 28 presets build byte for byte what they built.
6. Library pictures for the places and the four presets are real renders of them.
