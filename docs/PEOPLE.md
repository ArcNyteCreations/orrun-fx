# People who stand, look and talk

Commands that make a person, give them hair, a motion, a face that acts, and a line to say. Every one is an undo step, can be
used from code mode or an AI, and leaves ordinary keys and layers you can edit. Example: `examples/talking_character/clip.py`.

Plate armor has a guide of its own: [ARMOR.md](ARMOR.md). So do stones on skin and marble skin: [PATTERNS.md](PATTERNS.md).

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

## In the window

Add > Person, or the **Person** tab of the right sidebar, makes someone and is the place for all of this: Body, Clothes, Hair, Moves and
Face. A click on someone in the view picks them. Each control is one command below and one undo step. For "Walk there", "Sit there",
"Turn there" and "Look there", press the button and click the place or the thing in the view (Esc leaves it), or name it under Where.

## Who

`new_person(name, age, sex, weight, height_m, face, tone, eyes, shirt, shorts)` blends the MakeHuman artists' shapes (CC0) for that
age and puts our skeleton in. It takes one to four minutes with the skin.

**Their skin is the creator's** (docs/characters/SKIN.md): pigment and blood by part of the face and body, light freckles on pale skin,
moles that come with the years, pores at their real width (small on children), fine lines and fingerprints, and a sheen that is not the
same everywhere. It is made with the person, from `tone` and `age`. The skin nodes and the Skin page still dress creator bodies only.

**Their eyes** are round balls under a clear cornea, with an iris 11.8 mm across at every age, as measured ones are. The lids ride over
the cornea when they shut.

**Everyone gets a T-shirt and shorts that are part of the body**: the skin beneath is not in the file. An adult can go without
(`base_layer=False`). Someone under 18 can't: there is no setting for it. Child shapes are drawn by artists, never scanned or
measured from real children.

## Ages

`age` is years (1 to 90) or a name: toddler, young child, child, older child, teenager, young adult, adult, middle-aged, older adult,
elder (`list_ages`). Heights are the medians of the CDC 2000 growth charts up to 20 and lose what people lose with age after that;
a child's head is as large for the body as measured children's are (Domljan et al. 2024). `height_m` sets another height.

`ears=False` leaves the sides of the head smooth, for someone who isn't human (also **Ears** on the Person page).

`change_person(name, age="elder")` changes someone who is already in the scene: a new body is made, the outfit is cut to it, and hair,
animation, face and lines stay. Travel in a walk is scaled to the new height. One undo step brings the old body back.

## Outfits

```python
e.character_outfit("Girl", "winter coat", colours={"coat": "red"}, without=["scarf"])
e.character_outfit("Girl", fabrics={"coat": "canvas"}, fit="loose")   # changes the one she wears
e.character_outfit("Girl", "none")
```

Clothes that are really sewn (they hang, fold and swing) are made from words under **Sewn outfit** on the same page: see
[CLOTH.md](CLOTH.md) "Sewn clothes on your people".

Ready outfits: t-shirt and jeans, shirt and trousers, jumper and jeans, tracksuit, t-shirt and shorts, summer dress, jumper and skirt,
pyjamas, winter coat, evening gown, villager, village dress, traveller, ranger, mage robe, noble. `list_outfits` names every piece, colour
and fabric. They go on any character with our own skeleton, of any age and build, in about three seconds.

| Choice | What it does |
| --- | --- |
| `colours`, `fabrics` | by piece; a colour is a name or three numbers (sRGB, 0 to 1). A dress's or coat's skirts follow it unless named |
| `fit` | slim, regular, loose |
| `without` | leaves pieces out |
| `pieces` | changes a piece's cut (`{"top": {"sleeve": 1.9, "neck": "v"}}`: 1 is the elbow, 2 the wrist) or adds one (`{"belt": {"kind": "belt"}}`) |

The clothes follow the skeleton and what simulated flesh does; skirts and cloaks are kept out of the legs and arms. They are not a cloth
simulation: they don't swing or catch the wind. For that, make a garment with the cloth tools (docs/CLOTH.md). Skin well under
the clothes isn't drawn, so it can't come through.

## Hair

`character_hair(name, style, colour, settings)`. `none` takes it off. Colours: black, dark brown, brown, light brown, red, blonde, grey, or
`melanin` and `redness` as numbers. Styles: short, bob, buzz cut, crew cut, side part, slicked back, pixie, short curls, afro, bob with a
fringe, shoulder length, long straight, long wavy, long curls, ponytail, low ponytail, pigtails, bun.

| Setting | What it does |
| --- | --- |
| `length` | in eye-to-crown heights: of a hair for short and tied styles, how far under the eyes the ends hang for the others |
| `fringe` | 0 none to 1 cut from deep behind the hairline |
| `part` | -1 to 1, where the parting is |
| `wave`, `curl`, `volume` | how wavy, how tightly coiled, how far it stands off the head |
| `count`, `seed` | film hairs (60,000), another scatter of the same style |

420 guide hairs are moved by the hair solver (gravity, air, the head they rest on); film hairs follow the guides near them. Brows and
lashes come with every person and ride the skin, so they follow blinks and frowns. The viewport shows 5,000 of the hairs.
Long hair is laid on the shoulders, or on the clothes there, wherever the head turns. While a pose is dragged by hand, hair only rides the head.

`character_facial_hair(name, beard, brows, length, colour)`: beards are stubble, short, full, long, goatee and moustache (from 16 years
on), brows natural, thin, thick, straight, arched and bushy. A beard follows the jaw when the person talks.

## Moving and looking

These work on people from `new_person` and on bodies imported from an FBX with face shapes (Character Creator's, say).


- `character_motion(name, "stand")`: motion capture of a real person at ease, and some seventy more: waves, walks, fights. Poses,
  "walk to here", "sit on this" and the rest of what people can be told to do: [MOTIONS.md](MOTIONS.md).
- `character_look_at(name, target, frame)`: the eyes go first, the head follows and takes `head` of the turn, on a wide turn the upper back helps, a small blink
  goes with it, and the eyes hold the target while the body moves. `short_by` says how many degrees were out of reach.
- `face_blink(name, start, end)`: uneven blinks, or exactly at the frames in `at`.
- `face_expression(name, "wonder", frame, amount)` and `face_shapes(name, {"jawOpen": 0.4}, frame)`: the 52 ARKit shapes. They are
  channels named `face:jawOpen`, so the dope sheet, curves and layers work on them.

- Posing by hand, breathing, and hands that hold on to things: [POSING.md](POSING.md).

## Talking

`character_say(name, text, voice)` makes up a voice from your description (Qwen3-TTS; it copies nobody) and moves the face to it
(NVIDIA Audio2Face-3D). The head dips on the stressed syllables and wanders a little between them while the eyes stay on what
they look at; `head` says how much (0 keeps it still). `sound="line.wav"` uses a recording. Both models are optional downloads in Help > Components: `audio2face`
(741 MB, runs on the processor in seconds) and, for typed lines, `qwen3-tts` (12 GB, wants a graphics card).

A line's face is a layer named after it (`line 1`): fade it for a mumble, mute it to silence the line too. Its sound goes into
rendered videos at its frame, mixed with the video's Sound file if there is one. A shot sped up or slowed down with frame mapping starts the
line on the right picture but does not stretch the voice.

## Not there yet

Sound while the timeline plays, outfits that
swing by cloth simulation.
