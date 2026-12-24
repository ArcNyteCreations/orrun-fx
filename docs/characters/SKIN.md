# Skin, marks, eyes and peoples

Every character made in the creator has a skin made of nodes: its tone, freckles, moles, age spots, eyes, hair colour and
shine. The creator's sliders set those same nodes. Renders work the skin out from pigment and blood, so a dark skin is not a
pale one painted over.

## The chain

```
People > Skin Tone > Freckles > Moles > Age Spots > Skin Pigment > People's Details > Skin Surface > Eyes > Natural Hair > Character Skin
```

Every node is optional and there can be several of each: later nodes go over earlier ones. **Character Skin** ends the chain and
names who wears it: one name, several with commas between, or `crowd*`. When two name the same character, the one that dresses
fewer characters wins.

| Node | What it does |
| --- | --- |
| People | Draws a person from a people, or a blend of up to three |
| Skin Tone | Tone 0 (lightest) to 1 (darkest) in even steps of lightness, undertone, redness, tan, age, unevenness, veins. *Set by pigments* gives melanin, blood and the rest directly |
| Freckles | Marks per square centimetre where they are densest; any tone |
| Moles, Age Spots | A count: 30 is thirty |
| Skin Pigment | A pigment people don't have (green, blue), even or in patches; tone, blood and marks show through it |
| People's Details | What a people has here or there: an orc's dark blotches, pale palms, dark lips and nails. A People node brings them by itself |
| Skin Shine | Roughness of one part: an oily nose, dry elbows |
| Skin Surface | Roughness, IOR, specular, anisotropy, coat, sheen, thin film and scatter distance of the whole skin |
| Eyes, Natural Hair | Iris, white, pupil; the pigment and the curl of the hair |
| Hair Color and Curl | Colours and curls a groom's fibres. Wire the skin into it and the hair follows the person. Put it after a simulation |

**Part.** The nodes that add a layer (tone, marks, pigment, shine) have a *Part*: whole body, all but the face, head, face,
cheeks, nose, nose and cheeks, lips, eyelids, ears, scalp, neck, torso, chest and shoulders, arms, elbows, hands, backs of the hands, palms,
fingertips, knuckles, nail beds, legs, knees, feet, soles and sun-exposed skin. For any other place, wire a value into *Mask*.

**Marks** keep their places: more of them adds to the ones there, another body carries them in the same spots, and *Seed* moves
them. *Instead of the freckles so far* drops the ones an earlier node (a People) made.

**Palms and soles** stay light on dark skin by themselves, as measured. A Skin Tone on `palms` changes them.

**Keyframes** work on every number. Each new value bakes the skin again (about 12 s a frame), so animate skin only where it matters.

## Peoples

A people is a JSON file of means and spreads (`src/orrunfx/character/data/peoples`): african, east_asian, european,
middle_eastern, south_asian, southeast_asian, human, elf, orc. Copy one into your own peoples folder (`list_peoples` names it), change it, and it is
one more; under one of our names it replaces ours. `shape` moves body sliders, so an orc is broad. `details` are
layers on one part or in patches, each with a `kind` (pigment, shine, freckles, moles, age spots), a `part` and the settings of that
node; pigment in the details fades when the skin's own added pigment is taken away. How curly each people's hair is, is judged: no
published table of it was used.

Skin colour does not tell peoples apart: over 14,000 measurements of eight groups, nine in ten had a match nobody could tell apart in another group
([Lu 2026](https://doi.org/10.1111/srt.70343)). A people only gives starting values. The tones of the East Asian, European,
Middle Eastern and Southeast Asian files start from published inner-arm measurements
([Xiao 2017](https://doi.org/10.1111/srt.12295)); the files' notes say which numbers are judged.

## Commands

```python
new_character("mira", seed=4, people={"elf": 1, "european": 2}, age=60)
set_character_skin("mira", {"tone": 0.6, "freckles": 3, "eye_colour": [0.1, 0.3, 0.2]})
apply_people("mira", "orc", seed=2)            # draws a new person into the same nodes
create_character_batch(20, "crowd", people={"african": 1, "european": 1})   # one People node, twenty different people
```

`character_skin` lists the sliders with the node and setting each one is. Moving a slider whose setting has keyframes sets a key at the current frame. A setting that an expression or a wire
drives is changed there. Sliders leave nodes alone that reach only part of the body, by Part, Mask or an Amount under 1. A published package carries its skin (`skin.json`).

## The Skin page

*Create > Skin* in the Character workspace shows the same settings: up to three peoples and the number of the person to draw, ten
tones to start from, and sliders for skin, marks, hair and eyes, the added pigment and the surface. Each change is one undo step on
the character's nodes.

## Pores and fine wrinkles

At 1 mm (and up to 1.5) a skin has pores, the fine net of skin lines, the creases of the hands, fingerprints and palm lines: the
detail recipe of [C2](C2.md), worked out by the renderer where a ray meets the skin. *Pores* and *Fine wrinkles* on Skin Surface
scale them, and age deepens them. A pore stops growing at 0.25 mm and then there are more of them; a wrinkle stops at 0.1 mm deep. Cheek pores follow [Flament 2015](https://doi.org/10.2147/CCID.S74401).

## Definition

*Definition* on Skin Surface (and on the Skin page) says how much close-up detail a skin shows. New characters start at 1.

- **Fine lines** get deeper everywhere: about 30 µm on a face and 40 µm on the body at 1, against 12 and 22 at 0. Primary skin
  lines measure 20 to 100 µm ([review](https://pmc.ncbi.nlm.nih.gov/articles/PMC11202021/)).
- **Pores** on a face get their full width, about 0.5 mm on the cheeks ([Flament 2015](https://doi.org/10.2147/CCID.S74401)); at 0 they
  stop at 0.25 mm. The nose, forehead and chin are judged against the cheeks, not measured.
- **The face** also gets the small differences in pigment and blood, 1 to 7 mm across, that were measured on three scanned heads. The
  heads differ by 2 to 3 times, so anything from 0.5 to 2 is a real face.

Lips also get a thinner skin and so come out redder (a* 16 instead of 15, where the face has 11), as real lips are against the skin
round them. Oil lies in patches of 2 to 7 mm, so highlights break up instead of ending in a clean edge like on plastic.

Nothing was measured for the body's colors at that size, so they stay as they are. A Skin Surface saved before Definition existed keeps
its look: it counts as 0 until you move the slider, which moves the node to its newest version.

## Rendering

The first render of a body bakes its skin at 1 mm (about one to two minutes); another skin on the same body takes seconds, and
after that it is read from the cache (`skin-cache` beside your characters, safe to delete). *Detail* on Character Skin goes
from 0.5 to 4 mm; a background character gets 2 mm at the finest, a crowd one 3 and a far one 4, and each body bakes once (the newest 12 bodies are kept, and older ones while the cache is under 6 GB). The solid view shows tone, parts and pigment; marks and open eyes are finer than its mesh and show in the
Rendered view and in renders.

An imported body keeps its file's skin: these nodes dress characters made in the creator.
