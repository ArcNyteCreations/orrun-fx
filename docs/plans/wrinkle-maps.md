# Characters: skin that creases as the face moves

Asked by Arc 2026-12-26 (Pacific): bring Character Creator 4's moving wrinkle maps into Import Body, driven by our 52 face
shapes. Part of making people hold up in close-ups. Follows `import-face.md` and `import-skin-detail.md`.

## Goal
File > Import Body reads a head's Expression Wrinkles, and its skin creases in a frown, a smile or a shut eye, in Rendered view
and in final renders.

## What Character Creator has
Three more skins for the head beside the resting one, each with colour, normal, roughness and a grey "flow" picture. They
are whole skins, not differences. 43 to 47 rules say which soft region of which skin a face shape brings in, and how far. The
export lists the pictures and rules in the .json. It does not hold the regions or the shape table: those stay in the program.

## Method
1. **Reading** (`character/cc_look.py`). Each wrinkle skin is finished exactly as the resting skin is (second normal map,
   micro-normal, roughness by area), so only the creases differ.
2. **Storing** (`character/skin_detail.py`). The head's tiles get what each skin changes: bump and roughness at the head's own
   detail, colour at half of it, as half floats. The body's tiles get nothing.
3. **How far** (`character/wrinkles.py`). Face shapes give each rule an amount; shapes that share a rule add up. Amount times
   region, summed over a skin's rules, gives `v` at each point of the mesh; the flow holds late creases back: `v * min(flow + v, 1)`.
   Shapes that overlap stop at the whole skin; the user's strength then goes on that.
4. **Drawing** (`field.slang`). At a hit the three amounts are read between the triangle's points. Of the three skins' changes the
   strongest rise and the strongest fall are added, so skins that overlap don't pile up.
5. **Regions.** Read from Character Creator where it is installed on the importing computer; its files are never copied or shipped.
   Without it, soft ovals of our own at the measured places. The import says which it used.

The table of shapes and the way the three skins are joined were read from Character Creator's settings and from the behaviour of
cc_blender_tools (GPL: facts only, no code). Two mistakes there are not repeated: Character Creator's file gives the upper left lip
the smile's region, and the add-on swaps two lip corners.

## Settings
Blender itself has no wrinkle maps: its FBX importer drops them. cc_blender_tools, the add-on that has them, against ours:

| cc_blender_tools | Here |
| --- | --- |
| overall strength, 0 to 2 (above 1 the creases get deeper; theirs stops at the whole skin) | `character_wrinkles(strength)`, changeable after import |
| strength of 13 regions, 0 to 2 | `regions` |
| curve of 13 regions, 0.25 to 2 | `curves` |
| Character Creator's own rate of appearance, crease line, redness and normal strength by region | **gap: set them in Character Creator before the export; it bakes them into the pictures** |
| neck creases when the head turns or tilts | **gap: only the jaw's sideways moves crease the neck** |
| speech shapes | our lip sync drives the 52, and those drive the creases |
| creases in the moving view (Eevee) | **gap: Rendered view and renders only; the moving view has one colour a point** |

## Out of scope
Wrinkles for people made in the app and for bodies without the maps; displacement (the maps have none); keying the strength.

## Also in this build: people up close
- **Stubble from dark skin.** The skin fit took a tear duct, a lip's corner and the feet for hair and grew stubble there. A body whose
  file has hair cards now grows none, and brows that are painted on stay as painted.
- **Hair base drawn solid.** Sella's scalp has a grey JPEG as its opacity, and 22 tinted pixels in a million made it count as a colour
  picture. A few such pixels no longer matter.
- **Colour and shine are the file's.** Stored colour is within 0.3 of the picture (Lab). Character Creator's own test pictures have a
  cool tint, so ours look yellower beside them; that is not corrected.
- **Eyes, lashes and hair of people made in the app** (`person_eyes.py`, `hairdo.py`): an iris 11.8 mm across at any age under a clear
  cornea, lids that ride over it, more and darker lashes, fuller brows, hair flat along its parting.
- **Lips of people made in the app** touch at rest (the artists' mouths stood up to 0.8 mm open, a black line), and the iris fades into
  the white over 0.6 mm instead of ending in steps.
- **Blotches on people made in the app**: colour that varies over a few millimetres is down by 40 %; a woman's forehead varied twice as much as Kestrel's.
- **Milky eyes from the side**: the flat iris had a gloss of its own and mirrored the key light. The iris now has none; the cornea and the
  white keep theirs (made people and the creator's characters).
- **Speed of skin with our own relief** (pores, furrows, ridges): the relief was worked out at every step of the light under the skin.
  Now only where a ray is in the thin layer that holds it (`clear_of_relief`, `relief_g` in `field.slang`); the surface found is the same.
- **Open:** lower lip and under the eyes a little shinier than Character Creator's, a darker line between the lips, lip grooves
  stronger under grazing light. On people made in the app: no pink inner corner or wet lid line at
  the eye, simple ears, and skin colour no finer than 1 mm. Its skin shader isn't published; edge roughness and cavity strength stay unread.

## Acceptance
- W1 Every rule in a real export (Sella 47, Kestrel 43) is known. Each shape brings in its own side only.
- W2 On the tiles, each wrinkle skin's colour change is within 10 % of its picture's, its roughness within 0.02.
- W3 Drawn with one skin all the way in, a ball differs from the same ball baked with that skin's pictures by less than 5 % of
  what the skin changes; with none in it is the same picture as before.
- W4 On Sella and Kestrel (Obelisk only): a frown, a raised brow, a smile and a shut eye each show their creases, no edge of a
  region shows, and the resting face is unchanged. Our own regions against Character Creator's: correlation at least 0.8 for at least 45 of 47 rules.
- W5 Cost on the 4090: at most 10 % more time a frame and 700 MB more memory for a 4K head.
- W6 Kestrel, Sella and MainCharacter get no hair at eye corners, mouth, nose or feet.
- W7 A person made in the app: iris 11.8 mm, no lid cuts the cornea in a blink, no lock over the parting; a face picture shows it.

## Results (RTX 4090, 2026-12-26 and 27)
- **W1, W2, W3** pass in `tests/character/test_wrinkles.py` and `test_import_skin_detail.py`; W1 also on the real exports.
- **W4, Kestrel:** all six expressions crease in the right place, a left wink only on her left side, no edge of a region or seam shows,
  and at rest the picture is the same with and without the wrinkles (largest difference 1 of 255). After a smile she goes back to
  exactly the same resting picture.
- **W4, Sella:** the same holds for her. In her smile the outer line on each cheek is short and starts abruptly; not compared with
  Character Creator.
- **W5:** (again on the later code: 0.1 % and 426 MiB) three 1200 px pictures each: median 128.6 s with the wrinkles, 127.9 s without (0.5 %, less than pictures differ among
  themselves), and 459 MiB more memory.
- **W7:** the woman made in the app has clear brown eyes from the front and the side, and closed lips. Brightness on her forehead varies
  about half as much as before (1.05 to 0.44 % over 2 to 6 pixels), on her cheek a fifth to two fifths less.
- **Speed of skin with relief:** 2.83 s a sample to 0.69 s at 640 px, the same picture.
