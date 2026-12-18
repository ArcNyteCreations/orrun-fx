# Plan: scene composition and out-of-core hooks (rc.1 blocker)

Thread "Core: scene format for composition and out-of-core", branch `claude/project-thread-p1fxt0`.
Source: judge round 2026-12-18 (`judges/2026-12-18/roadmap/VERDICT.md`, item 2). Owner picked the
"USD core subset now" option on 2026-12-18. Written after the build had started, because the plan-file rule came
in mid-phase. The goal and scope are the ones briefed to the owner before any code was written.

## Goal

Freeze a scene and brick format for rc.1 that will not need a breaking migration for layered shots, asset
references, animated fields or out-of-core paging.

## Scope

1. Scene format 13: `compose` block with sublayers, references and payloads, sparse own opinions with `$delete`,
   orphans kept, strength order like USD's LIVRPS (local, sublayers, references, payloads).
2. Time: reference `translate`/`scale` time samples; brick objects' store sequences (`bricks[].frames`, held).
3. USD mapping: a doc table and `export_usd_layers`, one `.usda` per layer with the same arcs.
4. Out-of-core hooks: brick manifest v2 with per-chunk summaries, `open_index` without chunk reads, a
   residency rule written into BRICK_LAYOUT.md.
5. Engine commands (MCP group `compose`), undo, autosave shape, old-file corpus entries, docs.

## Out of scope

Variants, inherits, specializes, relocates; USD layer import; UsdVol/NanoVDB export of stores; the paging itself
(GPU brick pool, miss feedback); instance transforms for referenced brick objects in the renderer; a Layers panel
in the UI; composing scene-held cloth parts; the motion blur shutter (the motion blur thread owns it).

## Acceptance checks

- A1 Format 12 and older files open unchanged (corpus, `tests/core/test_versions.py`).
- A2 A shot with a sublayer saves only what differs; a later change in the layer shows on reopen; the shot's
  overrides and deletes still apply.
- A3 Two references of one prop are two objects, moved and scaled as one, time samples become linear keys; the
  references join the scene's solvers and tank.
- A4 A payload unloads and reloads; overrides and deletes on it survive as orphans, through save and load.
- A5 Undo and redo across arc changes; layer loops and missing layers are refused with the file name; a layer
  that goes missing after load does not block saving.
- A6 Brick store sequences: bake, hold between samples, save and load, edits change the first frame.
- A7 Manifest v2: index counts and boxes match the store; `near` 0 on surface chunks; version 1 still opens.
- A8 The exported `.usda` stack composes in OpenUSD like the scene (override over reference, sublayer content,
  deletes inactive, time samples, payload absent with LoadNone).
- A9 No GPU, no new outside dependency; ruff clean, type-check ratchet clean; existing tests stay green.
- A10 Docs: COMPOSITION.md, SCENE_FORMAT.md row 13, BRICK_LAYOUT.md "Streaming", CACHE_FORMATS.md, AGENTS.md group.

## Cost

Briefed at about 3 agent days. Measure actual in the PR.
