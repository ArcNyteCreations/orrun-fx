# Characters: imported skin keeps its pictures' full detail

Asked by Arc 2026-12-24 (Pacific): imported CC4 skin should hold up beside CC4 in a close-up, under the same lights.
Arc ruled out adding our own pores to a body that brings its own bump. Follows `import-body-textures.md`.

## Goal
File > Import Body stores each part of the skin as finely as its own picture, uses the file's roughness, and combines
Character Creator's main normal map, second normal map and tiled micro-normal the way Character Creator does.

## Method
1. **Shape and detail apart** (`character/skin_detail.py`). The skin's shape stays in 1 mm cells (a body mesh's own
   triangles are 2 to 5 mm). Its surface tiles get as many texels a side as the part's finest picture needs: about
   64 for a 4K face (0.12 mm), 32 to 44 for a 4K body, arm or leg (0.19 to 0.25 mm).
2. **One skin, several stores.** Texels a tile are one number a store, so parts with different needs get a store
   each. All are cut from the same bricks and share one posed shell; each part draws only inside its own triangles'
   prisms. Neighbours meet on the same wall with the same surface, so there is no gap and no overlap.
3. **Skin values** (melanin, blood ...) come from the 1 mm fit used today, which settles hair, lips and local blood.
   Each fine texel then moves melanin and blood only as far as its own colour asks.
4. **Character Creator's settings** (`character/cc_look.py`) are read from the .json beside the file, by material name:
   normal strength, second normal map and strength, micro-normal, its mask, strength and tiling, and the roughness
   scales by area. What is too fine for the texels is added to roughness instead of being lost.
5. Nothing of ours is added where the file has bump. Bodies without a normal map keep our pores, as today.

## Settings
`import_body`: `skin_mm` 0 now means "the pictures' own detail" (a number still sets one size for the whole skin, as
before), `bump` and `micro_bump` (times the file's own strength), `skin_roughness` (added to the file's).

Blender's settings, read from Blender 5.3.1: its FBX, OBJ, glTF and USD importers have no skin setting at all; they
link colour, roughness and normal pictures at full size to a Principled material and drop Character Creator's
micro-normal. Its material then offers normal strength, roughness and subsurface. Ours against that:

| Blender | Here |
| --- | --- |
| pictures at full size | normal and roughness: yes. Colour: full on the finest part, half elsewhere |
| normal strength, roughness | at import (`bump`, `skin_roughness`), **gap: not changeable afterwards without importing again** |
| subsurface weight, radius | comes from the skin values, not a slider; Skin Adjust is for scanned heads only |
| specular level per texel (CC4's SpecMask, `_Specular`) | yes, up to our skin's own level (1.44, CC4's 0.4); **gap: not above it** |
| micro-normal | read here; Blender's importers ignore it |

## See-through parts (added 2026-12-24: Blender draws them, so we do)
Lashes, brows and hair cards are kept as the triangles they are, with their picture of colour and opacity (up to 2048
pixels a side of what they use), and the film renderer reads it at every hit, shadows too. Cornea and tear line are thin
clear films with a real reflection; the eye then loses the wet coat that stood in for them. Character Creator's tint,
opacity and hair colours (root, tip, dyes) and plain shine are read from the .json; its hair shader isn't published, so they
are mixed as cc_blender_tools does (see Third round). All of it is body points, so poses and face shapes carry it.

| Blender | Here |
| --- | --- |
| colour and opacity pictures on cards | yes |
| roughness and normal pictures on cards | **gap: one roughness a card, its own smooth normal** |
| cards in the moving view | **gap: left out there, drawn in Rendered stills and renders** |
| holes in parts that are mostly solid (lace) | **gap: a part more than 90 % solid is drawn solid** |

Character Creator's eye shadow shell has an empty opacity picture, so Blender shows nothing there and neither do we: the
lids shade the eye themselves.

## Out of scope
Displacement, CC4's edge-roughness trick, its colour sliders on the picture (unless its export
bakes them in), changing the look after import.

## Acceptance (automated, free body, made-up pictures)
- **D1** the baked normal of a 0.12 mm pattern keeps at least 80 % of the picture's contrast; at 1 mm it is lost.
- **D2** skin values turned back into colour are within 3 dE of the picture (mean), stripes included.
- **D3** baked roughness is within 3 of 255 of the file's; a file without one keeps our own values.
- **D4** at a border between two parts, the skin has no hole and no doubled surface, at rest and posed.
- **D5** the micro-normal: right tiling, mask and strength, either green direction; its unresolved part goes to roughness.
- **D6** a number for `skin_mm` still gives one store of that size, and older imports still open. Two things differ from
  before on purpose: a roughness picture is used, and bump is no longer upside down (see Results).
- **D7** memory, disk and time of a whole body with 4K pictures, reported below.
- **D9** a card shows its picture where it is solid and the thing behind it where it isn't; a cornea is clear; both move
  with the body; the denoiser's guides see past cards.
- **D8** the CC4 test lights and cameras (`examples/cc4_compare/`) match the setup sheet's numbers.

- **D10** two skin surfaces 0.3 mm apart (closed lips) both stay in the store, whole.
- **D11** rendered skin shows the picture's colour, pale and pink skin included.
- **D12** a ray meets imported skin where the body's own triangles are, also between lips 0.05 mm apart, posed.
- **D13** an eye's picture has the iris and pupil size of the cornea's settings; settings and pictures not used are named.

The look check against CC4 on the licensed body runs on the owner's PC only, once that is free.

## Results (2026-12-24, 4 CPU cores, free body with made-up pictures)
- D1 to D3, on a 10 cm ball: 0.125 mm and 0.22 mm stores keep 91 and 92 % of the bump's contrast; skin 0.5 dE off (mean),
  roughness under 1 of 255. D4: every tested spot on the border lies in exactly one part, at rest and squashed. D5, D6: tests.
  All in `tests/character/test_import_skin_detail.py`.
- D7, whole body (27,420 triangles, four materials of 4K): 155 s for the textures (about 50 s of it the 1 mm fit),
  4.0 GB of memory at the peak (the 1 mm fit's), 307 MB on disk. Its pictures covered 0.24 to 0.46 mm a texel; a CC4 body with
  a 0.12 mm face has about 2.5 times the texels, so expect 4 to 5 minutes and 700 to 800 MB there (an estimate; Kestrel took under 6.5 minutes on the PC).
- First run on Kestrel found two faults, both fixed: a part spread over the body (nails) got more levels than the renderer
  takes, so it is now cut into stores by hand and foot; and Qt can't open Character Creator's .tga masks, so we read them.
- D8: `examples/cc4_compare/compare.py`, its lights and cameras tested against the sheet's numbers; no whole picture yet.
- The parts of one skin scatter light across their borders in the live view too (`pt.slang`).
- Found on the way: bump maps without tangents of their own (OBJ, FBX, USD) were read with up and down swapped. Fixed
  for imported bodies; props and the Scan Skin Import node still read them the old way, since their results are shipped.
- Character Creator's formulas are not published. Bump maps are added as slopes; roughness is the map times Original
  Roughness Strength, plus Micro Roughness Scale, plus each area's scale, to the power 0.75 on skin. To be checked against CC4's own pictures.
- The .json is read beside an FBX as well as an OBJ (tested through `import_package`). The FBX itself links only colour
  and normal map, so everything else comes from the .json.

- Kestrel's first pictures (2026-12-24, rendered on the owner's PC and measured against Cycles and CC4) showed three faults of the import:
  - **Lip line torn.** Surfaces less than about 2 mm apart run together in 1 mm cells. The skin is now stored from a copy of
    the rest shape with such places held apart (`skin_apart.py`), and the shell closes them again. Edges of lids can still
    miss specks: on a free head 0.5 % of spots had no surface near them, 2.2 % before. It takes 50 s of the import on a free
    body. A body with too much touching skin for it says so in the import's notes.
  - **Pale skin too dark, freckles weak.** The skin model can't make every colour a picture shows. Imported skin now takes
    only the spread of light from the model, and its colour from the picture (`SkinParams.exact`), on a test ball within 1.5 L*.
  - **Too glossy.** CC4 skin drawn at the roughness its settings add up to is shinier than in CC4. It is now raised to the
    power 0.75. That is the tuning of soupday's cc_blender_tools (Blender add-on for CC4 files, GPL-3.0: read for facts, no
    code taken), not CC4's published formula. On Kestrel in Cycles it came closer to CC4 than Unreal's mean of two
    highlights (1.22 times). The thin coat we put on every body is left off where the
    file brings a roughness. That closes part of the gap: lips, forehead and most of all the skin under the eyes stay shinier than CC4's. **Not read yet:** its
    cavity strength and mouth cavity map, lip gap shadow and edge roughness.
  - Not faults: bounced light, the stored roughness, and plain gloss (a ball matches Cycles within about 1 %). CC4's own picture is tinted
    cooler than the colour map, so our skin isn't tuned to it.

### Second round (2026-12-25)

- **Drawn on the mesh.** Skin that brings its own bump has no shape beyond its triangles, so rays now meet those (`ShellMap.on_sheet`) and the
  store only colours them. A store loses a surface where two lie closer than its cells: that was what left small holes at the lids, eye
  corners and lips. Skin without a bump picture still gets our relief and is drawn from its store as before.
- **Eyes** (`cc_look._eye`). CC4 publishes no formula; `IRIS_SEEN` and `PUPIL_SEEN` are read off one body's CC4 picture. Our cornea bends no
  light, so the lens' effect is in the picture. **Gap:** no parallax from the side; iris depth, iris and sclera normals and corner darkness unused.
- **Shade round the eyes** (`_eye_shadow`). The ranges are as cc_blender_tools hands them on; strengths are taken as written, not fitted.
  The sheet is a filter with no light of its own: drawn as a lit card it turned black pupils brown.
  **Gap:** the arcs, blur, offsets and tear duct contrast are not used.
- **Clear cards and the skin just behind them.** A ray that passed a card went on 0.01 mm behind it, past any skin in that gap: thin black
  lines where a brow card crosses the forehead. It now looks for skin from the card itself on (`g_sheet_back`, scene.slang).
- **Light under the skin passes what lies in the skin** (`walk_passes`, film.slang): hair cards that dip into it, and other parts of the body,
  such as an eyeball behind a lid. As walls they took red light away. Blender's walk also meets only its own object. A part that closes the
  skin from outside (a nail) still ends the walk.
- **Hair and brow colours are light, not screen numbers**: read the other way brows came out 7 to 11 L* too dark.
- **Clear films** reflected a lamp only when the reflection was picked, and then counted its rarity again, so eye highlights were speckled.

### Third round (2026-12-25)

Read from cc_blender_tools' node groups (facts only, no code), each checked against CC4's own picture of the body.

- **Brows too dark, gray and streaky.** The hair colour was multiplied by the picture's light and dark. With root and tip at full strength
  nothing of the picture's colour is left; CC4 shows one even brown too. The plain shine of a card is "Hair Specular Map Strength" times a
  normal surface's half (0.1 here: a fifth of what we drew, which is what grayed them). Dyes fade in smoothly.
  **Gap:** no highlight along the hair, no light through it, and vertex colours are not read.
- **Inner eye corners.** Black only without bounced light, where no lamp reaches them; with it they are red-brown (median L* 34 against 36).
  CC4 has no shade past "Tear Duct Position", ours was darkest there.
- **No shine inside mouth and nostrils** (`Mouth Cavity Mask and AO`: red, green, blue). Its darkening (nostril, lip gap, inner mouth
  AO) is left out on purpose: traced light finds those places dark by itself. `Edge Roughness Multiplier` has no published meaning, and
  cc_blender_tools leaves it out too.
- **Freckles** (0.3 to 2.5 mm, red against green, on her cheek): 4.0 % in the picture, 3.9 % stored, 4.2 % rendered, 4.9 % in CC4's picture. So the
  import and the render keep what the picture has at that size; the evenly lit test ball keeps all of it too, and about 8 % less with shine on top.
  **Open:** over 1 to 5 mm we show about 0.75 of CC4's contrast, and an older Cycles picture was closer to CC4. Cause not found.
- **Open:** lower lip and under the eyes stay a little shinier than CC4 (brightest 1 %: about 2 L* with bounced light, 3 to 4 without).

## Next step, not done here
A CC4 FBX comes in at the wrong height (Kestrel: 1.797 m, approved 1.703 m). CC4 keeps body proportions as bone scale and
Import Body reads the rest shape under it. Applying the posed bones is not the small fix it looks like: Blender's posed
version of the same file is 1.595 m, wrong the other way. The fix has to find which transforms CC4 means as proportions.
Until then use the OBJ, its .mtl and .json.
