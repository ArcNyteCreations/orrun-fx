# Asset browser: the Library

Status: in build (one PR). Arc asked for it 2026-12-21 and again 2026-12-22 ("time for the asset browser", after the
weather clouds). Rewritten 2026-12-22 against main 7711b97 and PR 625 (painter phase 2), which it is stacked on.

## Goal
One **Library** panel that shows everything reusable with pictures, search and tags, and puts it in the shot with a
drag or a double-click. Code mode and MCP reach the same library.

## What exists already, and stays where it is
| Ready-made things | Their store | How the Library adds one |
| --- | --- | --- |
| Lighting presets (`look/lighting.py`) | code | `apply_light_preset` |
| Smoke and fire (`gas/presets.py`) | code | `create_pyro` |
| Terrain presets (`terrain/presets.py`) | code | `terrain_preset` node |
| Start scenes (`scene/presets.py`) | code | `new_scene` |
| Smart materials and the paint shelf (`paint/smart.py`) | code, `~/.orrunfx/paint/shelf` | `paint_smart_material` |
| Free materials, Poly Haven and ambientCG (`paint/library.py`, PR 625) | download cache | `paint_library_add` |
| Node assets (`core/assets.py`) | `.orrunasset` folder | `install_asset` + `create_node` |
| Skies: HDRIs (`look/lighting.py` HDRIS) | component folder | `set_lighting` |
| Sky covers (PR 609, `weather/cover.py`) | code | `set_sky_cover`, listed here once it merges |
| Weather presets (PR 609, `weather/presets.py`) | code | `create_weather`, listed here once it merges |

**Rule: one window, each part keeps its own store.** A part joins with one listing function in
`library/sources.py`; nothing is copied into a second library. The painter's separate Free Materials window goes away:
its menu entry opens the Library on Materials.

## Scope
1. **Saved assets** (`src/orrunfx/library/store.py`, Qt-free): a folder per asset (`asset.json` + `v1/`, `v2/`...).
   What can be saved: **objects** (any nodes with what feeds them, and cloth, bodies and characters, with the files
   they read copied in), **lighting**, **scenes**, **models** (.glb/.gltf), **skies** (.hdr/.exr). A version folder never
   changes once written. The index is a rebuildable cache; the folders are the truth.
2. **Versions and "where used"**: saving under the same name makes the next version. The scene remembers which
   asset and version each placed thing came from (`graph.library`, new scene format step), so the detail card lists
   the uses in the open scene and in a folder of scenes, and says when a newer version exists. A placed object is a
   copy and never changes by itself.
3. **Pictures**: shipped pictures for the built-in presets, the site's picture for free materials, and for saved
   things the view at the moment of saving (Retake replaces it). A thing without one shows its kind's icon.
4. **Panel** (a Stage drawer, pins like the others; tokens from `theme.py`): kind rail, search, tags, favourites,
   recent, picture size, detail card (about, versions, licence, uses, missing files). Drag into the shot places at the
   cursor; a material paints the shown field; a double-click or Add does the same at the middle.
   Right-click: Rename, Tags, Favourite, Retake picture, Export, Show in folder, Remove (to the library's trash,
   Undo in the message).
5. **Share**: `.orrunlib` bundles (zip, every file's SHA-256 listed and checked) and extra library folders,
   read-only unless opted in.
6. **Licence**: every item carries a licence and a source. "Look reference only" items show a badge, cannot be
   placed, and are never put in a bundle.
7. **Agents**: `library_search`, `library_info`, `library_place`, `library_save`, ... each placement is one undo step.

## Out of scope
Marketplace or cloud library, ShotGrid/Ayon/Kitsu, live locking, a USD resolver, AI tagging, film-quality or turntable
pictures, sim caches as assets (they belong to one shot), replacing a placed copy with a newer version in place.

## Acceptance
- 10,000 saved assets: searched in under 50 ms (`check_speed`); the index is read off the window's thread.
- Save, reopen: same listing with versions, tags and picture. Delete the index: the identical listing comes back.
- Scene keeps version N after N+1 is saved; "where used" finds each use, also in saved scenes on disk.
- Every kind places in one undo step, and undo restores the scene exactly.
- An object that reads files places on another machine: its files travel inside the asset.
- Bundle round trip gives the same files; a changed byte, a path outside the folder or a zip bomb is refused.
- Old `.orrunasset` files and `list_assets` unchanged; a format 22 scene file in `tests/data/scenes/` opens.
- Panel actions are in the UI monkey test; app shots at 1366 and 1920 for Arc before merge.
- A fresh reviewer checks the PR against this file.
