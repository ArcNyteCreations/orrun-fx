# Asset browser (one panel for everything reusable)

Status: planned (roadmap item, not started). Requested by the owner 2026-12-21 after a pipeline-readiness review
(project files `orrun-fx/review/pipeline-readiness/`) found no shared browser and weak asset management. Goal: the
app should feel polished, and reusing things should never mean hunting through menus or folders.

## Where we are (verified on main dbf4709)
- Node assets (`src/orrunfx/core/assets.py`): package nodes as `<name>-v<N>.orrunasset`, library folder
  (`%LOCALAPPDATA%\orrun-fx\assets`, `ORRUNFX_ASSET_DIR`), versions with Upgrade badge, commands `create_asset`,
  `list_assets`, `describe_asset`, `install_asset`, `save_asset`. They only show in the Add menu "Assets" list.
- Presets and material library exist as separate lists; characters, garments, HDRIs, scenes and caches have no shared
  place. `docs/FEATURE_PARITY.md` and `BLENDER_PARITY.md` mark the asset browser "Partial / Add".

## Goal
One **Library** panel in the Stage (a bench panel under the UI bible: pins to one edge, never tiled) that lists every
reusable thing, with thumbnails, search and tags, versions and "where used", and drag and drop into the shot or the
graph. The same library is reachable from code mode and MCP.

## Scope (one PR)
1. **Library core, Qt-free** (`src/orrunfx/library/`): one index over many roots (user library, project library,
   shared folder path set in settings). An asset = a file or folder + a small sidecar `asset.json`
   (id, name, kind, version, tags, licence, author, created, thumbnail, dependencies, content hash). Kinds:
   node asset, material/preset, character (grown or imported), garment/pattern, hair groom, HDRI/sky, lighting preset
   (PR 587), brick object/sculpt, scene/layer (composition), sim preset, cache.
   Index is a rebuildable cache (SQLite) over the folders; the files stay the truth.
2. **Versioning**: every save of the same name = next version; scenes pin the version they used (reuses the node
   asset rule: finished shots never change by surprise). Per-asset history, Upgrade/Keep per use, "where used" report
   across open scene and project (scans pins), dependency list (textures, HDRIs, parent assets), missing-file check.
3. **Thumbnails**: generated off the UI thread at 256 px with the viewport renderer, cached by content hash, with
   a turntable hover for characters. Film-quality thumbnails are optional later, never needed.
4. **Panel UI** (obsidian-glass Stage look, tokens from `theme.py`): grid/list toggle, kind chips, tag filter,
   search with the existing Find grammar, favourites, recent, sort, size slider; detail card with versions, licence,
   dependencies, "where used". Drag to the shot places the asset (characters/garments/props at the cursor on the
   ground or surface; HDRI/lighting preset sets the world/lights; material drops on the object under the cursor;
   node asset drops into the graph). Double-click opens, right-click: Rename, Tag, New version, Reveal, Export,
   Delete (to Trash, never hard delete).
5. **Publish and share**: "Add to Library" from any selection (object, garment, graph selection, scene layer);
   export/import a `.orrunlib` bundle (zip with sidecars and dependencies, SHA256 listed) for sharing; shared folder
   roots are read-only unless opted in, with a "changed underneath" warning.
6. **Code mode/MCP**: `library.search(...)`, `library.place(...)`, `library.publish(...)`, `library.versions(...)`
   typed API entries, plus agent help card. Placement is one undo step.
7. **Licensing and provenance**: each asset carries a licence field and a source; the panel shows a badge and the
   export dialog warns on look-reference-only assets (owner rule: paid scan packs are reference only unless the
   seller allows derivatives). No downloads from third-party sites in this phase.
8. **Starter content** limited to what we already ship or the licence allows (existing presets, materials, the 32
   lighting presets, a few HDRIs from CC0 sources). Each entry is listed in `components.toml`/`docs/COMPONENTS.md`
   when it is downloaded rather than bundled.

## Out of scope
Cloud/online library or marketplace, ShotGrid/Ayon/Kitsu publish hooks (they build on this index later), live
multi-user locking, USD asset resolver (later: the index becomes the resolver backend), AI tagging.

## Acceptance (measurable, automated)
- Index of 10,000 assets opens the panel in < 300 ms and searches in < 50 ms (`check_speed`).
- Add -> reopen app -> asset is present with version, tags and thumbnail; deleting the index and rebuilding gives the
  identical listing.
- Scene pins version N; publishing N+1 leaves the scene on N and shows an Upgrade badge; "where used" finds every use.
- Drag-drop placement for each kind is covered by the UI monkey test and a headless command test; one undo step each.
- Bundle round trip: export -> import on a clean library reproduces hashes; a tampered bundle is refused.
- `list_assets` and old `.orrunasset` files load unchanged (old files added to `tests/data/`); no shipped node or scene
  format changes in place.
- Verify: fresh subagent checks the PR against this file and the `dump_ui` tree; screenshots at 1366 and 1920 for the
  owner's look check.

## Order inside the single PR
core index + sidecars -> versions/pins/where-used -> thumbnails -> panel UI + drag/drop -> publish/bundle ->
code-mode API -> licence badges -> starter content. Size estimate 8-10 agent days (not measured).

## Dependencies and fit
Lands with or after UI bible phase S1 (pinned panels); uses Scene composition (format 13) for scene/layer assets and
the lighting PR 587 presets. Later: the readiness-review items "publish + path resolver" and an Ayon addon sit on top
of this index.
