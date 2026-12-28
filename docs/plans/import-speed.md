# Faster Import Body, and characters in the Library

**Goal.** Importing a CC4 body such as Kestrel takes less time and keeps every bit of her look, and a character saved to the Library comes back whole.

**In scope.** The skin conversion (`body_look.bake`), the first build of a look when a scene opens (`ShellMap`), and which files the Library keeps
for a character. **Out of scope.** Coarser skin or smaller pictures; reading the FBX or OBJ; the app's progress card (freezes work); the renderer.

**Acceptance.**
1. The stored skin is the same bytes when touching skin is held apart the same way (`scripts/time_import.py run ... --apart-as BEFORE`, then `same`).
2. Each compiled kernel agrees with a second method (`tests/core/test_native_skin.py`, `tests/core/native_cases.py`).
3. A saved character comes back with the same files and converts nothing (`tests/library/test_library_character.py`).
4. The conversion says how far it is and stops when asked, leaving no half-made look (`tests/character/test_import_skin_detail.py`).
5. Kestrel is timed before and after on the same PC, processor only.

## What changed
- `skin_follow`, `facing_normals`, `facing_near` and `wish_equations` are compiled; the numpy versions are gone.
- The 1 mm skin that the fine skin is cut from bakes only the tiles that are read, and none of their coarser levels.
- `skin_detail` works on up to 8 chunks at once, fewer where the memory is short (more are hardly faster and hold up the window).
- `ShellMap` measures its room with the compiled mesh query and finds its edges with `unique_pairs`: the same shells to the last bit. The depths it kept on disk
  between runs are gone: measuring them again now takes less than a second.
- Holding touching skin apart solves to 1e-8 instead of 1e-4 (see Results).
- The Library takes everything beside a character's USD file: look, face shapes and wrinkles too. Before, only the USD files went along, so a placed
  character had no skin and nothing said so.

## Results
Test body, 4 materials with 2K pictures, 4-core cloud box:

| Step | Before | After |
| --- | ---: | ---: |
| Holding touching skin apart | 53 s | 19 s |
| The rest of the skin conversion | 108 s | 71 s |
| First build of the skin when a scene opens | 27.8 s | 2.9 s |

With touching skin held apart the same way, all stored tiles are the same bytes.

**Touching skin.** The old solve stopped early (1e-4), so rounding alone moved touching skin by up to 0.03 mm: the old code differed that much from itself
when its input changed in the 13th digit. The store starts at the body's lowest point, so a toe that moves by a hair shifts every cell and changes
stored values all over the body by a step. Solved to 1e-8, the old and the new code agree (under 0.001 um).

Kestrel on Obelisk (i9-14900KF, processor only, one run each, other programs running beside it):

| | OBJ before | OBJ after | FBX before | FBX after |
| --- | ---: | ---: | ---: | ---: |
| Import | 265 s | 199 s | 335 s | 263 s |
| Peak memory | 5.3 GB | 8.5 GB | 8.0 GB | 9.1 GB |
| First build of her skin | 36 s | 3.6 s | 36 s | 3.5 s |

With `--apart-as` the first import, every channel of her stored skin and parts is the same bytes, for both files.

Most of what is left: reading and combining CC4's pictures (`cc_look.finish`, 44 to 74 s), the fine skin tiles (56 to 78 s), the other parts (33 s),
fitting the skin's colour (24 s) and the rig (18 s).
