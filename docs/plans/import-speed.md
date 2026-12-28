# Faster Import Body, and characters in the Library

**Goal.** Importing a CC4 body such as Kestrel takes less time and keeps every bit of her look, and a character saved to the Library comes back whole.

**In scope.** The skin conversion (`body_look.bake`), the first build of a look when a scene opens (`ShellMap`), and which files the Library keeps
for a character. **Out of scope.** Coarser skin or smaller pictures; reading the FBX or OBJ; the app's progress card (freezes work); the renderer.

**Acceptance.**
1. The stored skin is the same: `scripts/time_import.py same BEFORE AFTER`. Only where skin touches skin may it differ, by less than the solver's tolerance.
2. Each compiled kernel agrees with a second method (`tests/core/test_native_skin.py`, `tests/core/native_cases.py`).
3. A saved character comes back with the same files and converts nothing (`tests/library/test_library_character.py`).
4. The conversion says how far it is and stops when asked, leaving no half-made look (`tests/character/test_import_skin_detail.py`).
5. Kestrel is timed before and after on the same PC, processor only.

## What changed
- `skin_follow`, `facing_normals`, `facing_near` and `wish_equations` are compiled; the numpy versions are gone.
- The 1 mm skin that the fine skin is cut from bakes only the tiles that are read, and none of their coarser levels.
- `skin_detail` uses as many threads as the free memory allows (it was held to 6).
- `ShellMap` measures its room with the compiled mesh query: the same depths to the last bit.
- The Library takes everything beside a character's USD file: look, face shapes and wrinkles too. Before, only the USD files went along, so a placed
  character had no skin and nothing said so.

## Results
Test body, 4 materials with 2K pictures, 4-core cloud box:

| Step | Before | After |
| --- | ---: | ---: |
| Holding touching skin apart | 53 s | 19 s |
| The rest of the skin conversion | 108 s | 71 s |
| First build of the skin when a scene opens | 27.8 s | 2.9 s |

With touching skin held apart the same way, all stored tiles are the same bytes. The new solve lands up to 0.013 mm from the old one, inside its tolerance.

Kestrel on Obelisk (i9-14900KF, processor only), before: OBJ 265 s, FBX with wrinkles 335 s, first build of her skin 36 s, later 8 s. After: not timed yet.
