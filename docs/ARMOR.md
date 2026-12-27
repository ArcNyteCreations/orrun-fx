# Plate armor

Put a character in plate armor that fits their body, change any piece of it, and animate: the plates stay stiff, slide over each
other at the joints and keep clear of one another. Plan and measured results: [plans/plate-armor.md](plans/plate-armor.md).
Clothes, hair and ages are in [PEOPLE.md](PEOPLE.md).

## In the app
**Person > Armor.** Pick a ready armor; *No armor* takes it off. Under **Shape and metal**, *Change* says what the settings go over: all pieces, a
pair such as the pauldrons, or one side. *Worn* leaves a piece out. *Keep the arms clear of the plates* holds the arms out as far as the
breastplate needs, as anyone in armor has to; turn it off to have them exactly as animated. **Copy plates to the scene** makes each
piece an object of its own.

## For agents
```python
e.character_armor("Mara", "paladin")
e.character_armor("Mara", settings={"metal": "dark steel", "trim": "gold", "points": 0.8})        # over every piece
e.character_armor("Mara", pieces={"left pauldron": {"size": 1.6, "spikes": 3}, "helm": {"style": "barbute", "horns": 0.7}})
e.character_armor("Mara", without=["gauntlets"])       # [] wears everything again
e.armor_to_objects("Mara", ["helm"], kind="field")     # a helm to model with
```
`list_armors` gives the ready armors, metals, finishes, every setting with its usual value, and the limits. What is said last counts: a
setting for all pieces replaces the same setting given to one piece before.

## Pieces
helm, gorget, cuirass, fauld, tassets, pauldrons, rerebraces, couters, vambraces, gauntlets, cuisses, poleyns, greaves, sabatons. Each is
shaped from the body, over the ready outfit when one is worn. `over` is the room left for padding or mail (10 mm).

| Setting | What it does |
| --- | --- |
| `metal`, `trim` | a named metal, "leather" (in the piece's `leather`), or a colour as three numbers from 0 to 1; `trim` is the raised border ("none": no border) |
| `finish` | polished, satin, hammered, worn: smoothness, hammer marks, scratches and pits |
| `edge`, `edge_size`, `trim_width`, `thickness`, `clearance` | plain, rolled or roped edges; sizes in metres |
| `leather` | the straps and gloves |
| `keel`, `flutes`, `points`, `rivets` | a ridge down the middle, grooves, pointed outlines, how close the rivets stand (0: none) |
| `lames` | how many sliding plates a joint has |
| `size`, `wing`, `spikes` | pauldrons, couters and poleyns (a big pauldron with little `dome` is broad instead of high); `spikes` also on the helm and gauntlets |
| `guard` | the raised edge of a pauldron that guards the neck |
| `height`, `mantle` | the gorget: how high the collar goes, how far it spreads over the shoulders |
| `waist`, `belly` | the cuirass: how drawn in, how rounded in front |
| `emblem`, `emblem_size` | a raised star, cross or diamond on the breast, in the border's metal or leather |
| `dome` | pauldrons: from flat and sloping to bulging |
| `length`, `flare` | fauld and tassets; `length` also on the cuirass (lower ends it higher at the waist), `flare` on vambraces, gauntlets and greaves |
| `cuff`, `fingers` | gauntlets: the cuff's length, plates on the fingers or not; both at 0 leave a plain leather glove |
| `wrap` | cuisses and greaves: how far round the leg they go |
| `toe` | sabatons: how pointed |
| `style`, `visor`, `beak`, `tail`, `crest`, `horns`, `wings` | the helm: great helm, cross helm (pointed, closed, a cross over the face), close helm, barbute, sallet, open, circlet |

## How it moves
Lames at an elbow, knee or finger are parts of round surfaces about the joint's own axis, one inside the other, so they can't meet however
far it bends; at the shoulder, wrist, neck and ankle they are parts of balls. Each takes its share of the turn. Pauldrons, tassets, fauld and
mantle float: each frame they are moved off what lies under them, by the least turn and shift.

## Sword and shield
**In the app.** *Person > Armor > In the hands*: pick the hand and a new sword, a new shield or an object of the scene, then **Hold**. The fingers close on
it and it moves with the hand. *From this frame on* takes it up (or, with **Let go**, puts it down) at the frame shown. Both weapons are nodes
(Add > Geometry: *Sword*, *Shield*) whose shape, metals, paint, pattern, emblem and wear are settings.

```python
e.hold_object("Mara", "sword")                                     # a new one; or the id of an object in the scene
e.hold_object("Mara", "shield", "left")                            # its straps are set to clear the arm and its armor
e.hold_object("Mara", "torch1", at=[0, 0, 0.1], along=[0, 0, 1], radius=0.015)   # anything else: where its handle is, in its own metres
e.hold_object("Mara", "shield1", "left", at=[0, 0.02, 0.38], along=[-1, 0, 0], front=[0, 0, -1], radius=0.012, lean=0)  # by its upper rim
e.hold_object("Mara", "sword1", frame=40, from_here=True)          # taken up in the shot
e.let_go("Mara", "right", frame=90, from_here=True)                # and put down
```
- A sword's point and a shield's top are +Z, a shield's face is -Y, and Position is the middle of the grip.
- Known grips: both nodes, and the Library's estoc, katana, saber, mace, war hammer and kite shield. The dagger lies beside its sheath as one model, so say its grip.
- The object is attached to the wrist ([ATTACH.md](ATTACH.md)) and the fingers are closed by an animation layer, *hold left* or *hold right*; change
  or remove either with the tools for them. Each finger bends until its skin meets the handle, so it fits a child's hand too; a handle very thick for the hand
  sinks into the root of the thumb by some millimetres. A shield also keeps the wrist straight.
- A hold is not a two-handed grip, and a held sword pushes nothing in a simulation by itself.

## Rendering, exports, cloth
- Pieces are named `Character.piece` (`Mara.left pauldron`), so object settings and looks of your own can be put on one.
- Exports write the plates frame by frame, like the outfits. Skin and cloth well under plates are left out, and a loose top is
  pressed in under them and just beside them; skirts hang over plated legs.
- `character.armory.colliders(character, times)` gives the outside of the plates, as open sheets with the same points at every time, for cloth to lie on.
- **Over sewn clothes** (`character/padding.py`; [CLOTH.md](CLOTH.md)): a gambeson, mail or a tabard is not simulated against the plates. Each
  frame it is drawn pressed in under those it lies beneath, layer under layer, fading out beside them; a sleeve answers only to its own arm's plates. A
  cloak or scarf worn with them goes over the breastplate and under the pauldrons, and a scarf lies over their edges at the neck. Leave
  room with `over` (16 mm suits a gambeson with mail and a tabard). Views, renders and baked frames show it; exports don't press the cloth yet.
- Hair on the head isn't drawn under a helm; brows, lashes and beard are.

## Limits
- An elbow bent past about 75 degrees or a knee past about 102 brings the plates either side of it into each other, where real ones would stop
  the limb. Little finger and thumb lames can touch on some hands.
- Arms crossed or hugging can bring plates of both arms together.
- For our own skeleton only. Mail is sewn clothing (CLOTH.md). No scale, engraving or dents yet.
- `detail` (5 mm) sets how fine the mesh is: a full harness is about 800,000 triangles, half that at 10 mm.
