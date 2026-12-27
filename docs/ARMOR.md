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
