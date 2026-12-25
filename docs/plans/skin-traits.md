# Characters: skin tone, marks, eyes and peoples as nodes

Asked 2026-12-24 01:40 UTC ("make every new character able to have things like freckles, lighter skin or darker"),
approved 01:52 UTC ("Build it"), as nodes 01:53 UTC ("Node base is good. We could have the body ones, face ones, for
different parts of the body"). One PR.

## Goal
Every character made in the creator has its own skin: tone, undertone, freckles, moles, age spots, eye and hair colour,
as nodes that can be stacked, masked and set per part of the body. The creator's sliders change the same nodes. Renders
show the biophysical skin, not one painted colour.

## Scope
1. **Wire type `skin`**: an ordered list of layers. Nodes, each with a *Part* (whole body, face, hands, ...), an amount
   and an optional value mask: People, Skin Tone, Freckles, Moles, Age Spots, Skin Pigment (non-human colour), Skin
   Surface, Eyes, Hair Color, and **Character Skin**, which gives the skin to one or more characters.
2. **Tone**: one slider, even steps of lightness, from the lightest to the darkest measured groups. Past melanin 0.43 the
   epidermis thickens; melanin alone stops at about L* 34.
3. **Palms and soles** stay light on dark skin: their pigment levels off as measured.
4. **Marks** are placed one by one on the skin, so a count is a count. The same seed keeps the same marks when the body
   or the amount changes. Freckles work on any tone.
5. **Peoples**: spreads of values in editable JSON files (humans by measured tone range, elf, orc, own); three can be
   blended by weight; a seed draws a person from the blend; any later node overrides it. A people can have *details*:
   layers on one part or in patches. The orc (asked 2026-12-24 02:38 UTC, "build a good orc skin") uses them.
6. **Pigment** in the renderer: a colour over the epidermis. Off by default, and then old renders keep their bits.
7. **Characters**: `new_character` and batches add the nodes; a published package carries its skin for other scenes; the
   live view shows the colours at once; a render bakes the skin once and keeps it.
8. **Panel** (Skin, Marks, Hair and eyes, Pigment, Advanced, People): a Skin page in the Create area, which the new stage UI leaves as it is.

9. **Hair curl** beside its color: 0 straight to 1 tight coils, from the people, given to a groom by *Hair Color and Curl*.

10. **Skin definition** (asked 2026-12-23, "we need skin definition"): pores, fine wrinkles, creases and fingerprints of the detail
    recipe on every creator character, with a slider each for pores and wrinkles.

## Out of scope
Scars, tattoos, new nose, lip, eye and jaw sliders, shape nodes per part, hair styles, painting masks on creator bodies.

## Blender's settings
| Blender | Here |
| --- | --- |
| Subsurface weight, radius, scale | Skin Surface: Scatter distance; the weight is always 1 and the radius follows from the skin's values |
| Subsurface method | the random walk only (Arc, 2026-12-20: no quality-lowering methods, so no Burley) |
| Subsurface IOR | Skin Surface: IOR (one for the surface and the walk, as real skin) |
| Subsurface anisotropy | missing: the walk uses reduced scattering, which already contains it |
| Roughness, IOR, specular level, tint, anisotropy | Skin Surface |
| Anisotropic rotation, tangent | missing for characters |
| Diffuse roughness | does not apply: the walk replaces the diffuse lobe |
| Coat weight, roughness, IOR, tint | Skin Surface |
| Sheen weight, roughness, tint | Skin Surface |
| Thin film thickness, IOR | Skin Surface |
| Base color, metallic, transmission, emission, alpha | do not apply to skin: the color comes from pigment and blood |
| Hair: melanin, redness, random color, roughness, radial roughness, random roughness, offset | Hair Color and Curl |
| Hair: coat, IOR, direct color, tint, absorption, cross-section shape (Huang) | missing: the renderer's fibres have a fixed IOR, round section and pigment only |

## Definition (follow-up, asked 2026-12-23: "I like the colors, but we need skin definition")
Goal: skin that reads as skin from a hand's width to a portrait. The first version's pores and lines were there but faint (contrast of 1.3 to
2.8 % below 1 mm).
- In: a Definition slider (Skin Surface version 2): deeper fine lines, face pores at their measured width, and the 1 to 7 mm
  color differences of scanned faces.
- Out: scars, tattoos, peach fuzz, color differences on the body at that size (no measurements), finer texels.
- **D1** at 0, and in older scenes, the skin is bit for bit what it was.
- **D2** on a face, pigment and blood swing as far as the scans' fitted noise, and twice as far at 2.
- **D3** the same cheek with it on and off, side by side, for Arc.

## Acceptance
- **A1** a new character's render shows its tone: the rendered skin within 3 dE of the color its nodes ask for.
- **A2** the tone slider reaches L* 20 and 74, in even steps (each tenth within 1 L* of an even step).
- **A3** palms on the measured pairs (below): mean error under 5 L*; on light skin they stay within 2 L* of today's.
- **A4** moles: the count asked for is the count placed; default counts in 12 to 58.
- **A5** marks stay where they are when the amount rises or the body changes.
- **A6** each part choice changes that part and leaves the rest alone.
- **A7** a scene without these nodes: same picture, same bits; pigment off: same bits.
- **A8** a blend of peoples lies between them; the same seed gives the same person; a node after People overrides it.
- **A9** save and reopen; package in another scene; a missing cache is baked again.
- **A10** every Blender setting above is there or listed as missing.
- **A11** an orc reads as skin: blotches, paler palms and soles, darker lips and nails, not one flat green.
- **A12** Arc looks at real app pictures before it merges.

## Sources
- Palm and ventral forearm L*, 15 people, CR-400: J. Biomed. Opt. 27(3) 036002 (2022), table 1,
  doi 10.1117/1.JBO.27.3.036002. Only the fitted line (palm = 46.5 + 0.262 forearm) is used.
- Moles of 2 mm and more, mean per body 12 to 58 by study: Jayasinghe et al. 2022, doi 10.1007/s13555-022-00806-x.
- Inner arm L*a*b* of four groups (187, 202, 145 and 426 people): Xiao et al. 2017, doi 10.1111/srt.12295. The European, East
  Asian, Middle Eastern and Southeast Asian tones start from it, with the instrument's surface reflection (0.035) taken off.
- Skin does not define a people: Lu et al. 2026, doi 10.1111/srt.70343. Its published means check the tones of all six groups.
- The Skin Spectra Archive states no license: nothing of it is in the repo or the app.

## Results (2026-12-24)
- **A1** in white light from everywhere, middle of the forehead, against what the skin's own values say there: tone 0.3 is off by
  3.2 (CIEDE2000), tone 0.8 by 2.1. The light one misses the 3 it was meant to hold by a little: renders are redder than the
  color model on light skin. That is the renderer's walk against the table, as before this change.
- **The renders found a bug**: the face, lips and nails set their own epidermis thickness, so on them every tone past 0.8 looked
  the same. The thickness of a darker skin now scales theirs (`test_every_tone_reaches_the_face`).
- **A11** orc, seed 0, median display color (sRGB): torso 87 106 60, palms 113 118 82, lips 80 75 53, knuckles 67 76 39.
- **Eyes**: the renders also showed skin over the eyes, since the renderer never read the edit that opened the lids. The lids are
  now open in the baked skin itself (`skin_body.open_lids`), and the fold of the closed lid under them no longer leaves cracks.
- **Freckles** were hard to see in the first close-up, so each spot is darker now.
- **Time**: a body's shape bakes once in about 13 s at 2 mm; each new skin on it takes seconds. A render's first shader compile
  on a CPU takes about 15 minutes, as for every film render.
- **Definition** (D1 to D3): the first try, deeper lines and face colors alone, barely changed a render at 0.25 mm a pixel, though its colors
  swing as the scans do (about 1.5 % in green from 1 to 4 mm). What was missing was pore width: the recipe held pores at 0.25 mm and real
  cheek pores are 0.45 to 0.53. With that they show clearly at 0.15 mm a pixel (CPU, 288 px, 32 passes).

## Skin that reads as human (asked 2026-12-24: "It could be the lighting but this doesn't look like human skin")

- Causes found: the test picture had one hard sun, a grey sky and rough color handling of its own; creator bodies have no hair or brows;
  and the people who do (`new_person`) had flat painted skin with one roughness and no relief.
- In: `new_person` bakes the creator's skin (`character/person_skin.py`); redder lips with Definition. Look check: three grown faces in the
  portrait light on the 4090 (`examples/talking_character/faces.py`), shown to Arc before it merges.
- Out: skin nodes on these people, new clothes or hair, the light presets (the talking clip's work).

## Pores lost in the render (found and fixed 2026-12-24)

People made by age kept the body file's smooth normals beside our pores. The renderer lights stored normals in place of the
relief's, so pores and lines got neither light nor shine. The same cheek in Blender Cycles (our shape, color, roughness and lamps)
showed them. Share of Cycles' pore pattern in the raw picture: 0.34 with the stored normals, 0.99 without; Cycles given the same smooth
normals drops to 0.30. `person_skin.wear` now takes them out. Characters from the creator never had them, and imported bodies keep
theirs: their bumps are in that map.

Once lit, the pores looked like pin pricks (Arc, 2026-12-24) and the fine lines like leather: both had been set while they were invisible. A
face's visible pores are now dips at most 0.06 mm deep (0.125 before), uneven in width and depth and stretched along the skin's tension;
there are fewer (90 a cm2 on a cheek, the top of Flament's 60-90) and a face's fine lines are 19 um deep instead of 48. On the test patch
in Cycles the fine L* contrast went from 2.15 to 1.06; Kestrel's CC4 cheek measured 1.16 there. This changes only Definition above 0.
