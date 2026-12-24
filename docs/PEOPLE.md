# People who stand, look and talk

Commands that make a person, give them hair, a motion, a face that acts, and a line to say. Every one is an undo step, can be
used from code mode or an AI, and leaves ordinary keys and layers you can edit. Example: `examples/talking_character/clip.py`.

## Quick start

```python
e.new_person("Girl", age=10, sex="female", eyes="hazel")
e.character_hair("Girl", "bob", "light brown", {"wave": 0.35})
e.character_motion("Girl", "stand", seconds=8)
e.face_blink("Girl", 0, 180)
e.character_look_at("Girl", [0.7, -3.0, 3.0], frame=30)
e.face_expression("Girl", "wonder", frame=56, amount=0.8)
e.character_say("Girl", "Oh, wow... It's so much bigger than I thought.",
                "A ten year old girl, clear soft voice, full of wonder", frame=62, feeling="wonder")
e.render_final("0-179", "clip.mp4")
```

## Who

`new_person(name, age, sex, weight, height_m, face, tone, eyes, shirt, shorts)` blends the MakeHuman artists' shapes (CC0) for that
age and puts our skeleton in. It takes one to four minutes with the skin.

**Their skin is the creator's** (docs/characters/SKIN.md): pigment and blood by part of the face and body, light freckles on pale skin,
moles that come with the years, pores at their real width (small on children), fine lines and fingerprints, and a sheen that is not the
same everywhere. It is made with the person, from `tone` and `age`; someone made before 2026-12-24 keeps the plain painted skin until they
are made again. The skin nodes and the Skin page still dress creator bodies only.

**Everyone gets a T-shirt and shorts that are part of the body**: the skin beneath is not in the file. An adult can go without
(`base_layer=False`). Someone under 18 can't: there is no setting for it. Child shapes are drawn by artists, never scanned or
measured from real children.

## Hair

`character_hair(name, style, colour, settings)`. Styles: `bob`, `short`; `none` takes it off. Colours: black, dark brown, brown,
light brown, red, blonde, grey, or `melanin` and `redness` as numbers.

| Setting | What it does |
| --- | --- |
| `length` | in eye-to-crown heights: of a hair for `short`, how far under the eyes the ends hang for `bob` |
| `fringe` | 0 none to 1 cut from deep behind the hairline |
| `part` | -1 to 1, where the parting is |
| `wave`, `volume` | how wavy, how far it stands off the head |
| `count`, `seed` | film hairs (60,000), another scatter of the same style |

420 guide hairs are moved by the hair solver (gravity, air, the head they rest on); film hairs follow the guides near them. Brows and
lashes come with every person and ride the skin, so they follow blinks and frowns. The viewport shows 5,000 of the hairs.
Hair meets the head and neck only, so styles end above the shoulders.

## Moving and looking

- `character_motion(name, "stand")`: motion capture of a real person at ease (100STYLE, CC BY 4.0: keep the credit
  `list_character_motions` gives). The layer `posture` lets the arms hang; fade it to taste.
- `character_look_at(name, target, frame)`: the eyes go first, the head follows and takes `head` of the turn, a small blink
  goes with it, and the eyes hold the target while the body moves. `short_by` says how many degrees were out of reach.
- `face_blink(name, start, end)`: uneven blinks, or exactly at the frames in `at`.
- `face_expression(name, "wonder", frame, amount)` and `face_shapes(name, {"jawOpen": 0.4}, frame)`: the 52 ARKit shapes. They are
  channels named `face:jawOpen`, so the dope sheet, curves and layers work on them.

## Talking

`character_say(name, text, voice)` makes up a voice from your description (Qwen3-TTS; it copies nobody) and moves the face to it
(NVIDIA Audio2Face-3D). `sound="line.wav"` uses a recording. Both models are optional downloads in Help > Components: `audio2face`
(741 MB, runs on the processor in seconds) and, for typed lines, `qwen3-tts` (12 GB, wants a graphics card).

A line's face is a layer named after it (`line 1`): fade it for a mumble, mute it to silence the line too. Its sound goes into
rendered videos at its frame, mixed with the video's Sound file if there is one. A shot sped up or slowed down with frame mapping starts the
line on the right picture but does not stretch the voice.

## Not there yet

Buttons and panels for these commands (the window is being rebuilt), sound while the timeline plays, clothes over the base layer from
the cloth tools, long hair on shoulders, more motions and hairstyles.
