---
name: scene-map
description: Read for the Scene map and minimap UI design
---
Status: merged (PR 562, 2026-12-19)
- Code: scene/scene_map.py (Qt-free core), render/scene_map_draw.py, app/scene_map.py (panel + minimap), core/map_commands.py (scene_map, map_select, map_fly_to; tool group "map"). Plan docs/plans/scene-map.md.
- Owner decisions: boxes + brick points, NOT splat dots; one box per object was too hard to read, so shape_boxes (<=8 fitted boxes per object); minimap on Shift+M corner card, expand to full Map (Ctrl+M). Map button on the bottom arm.
- CI gates new files hit: ty ratchet (full Qt enum names) and test_ui_lint (theme tokens, 4 px grid).
- Gotcha (issue 564): monkey exit segfault from node-editor Ctrl+C leaving Python QMimeData on clipboard; fixed with atexit clipboard clear. Any monkey ACTIONS change reshuffles the random sequence; find leaked QObjects with gc at pytest_unconfigure.
- Container monkey runs need ORRUNFX_LAVAPIPE_ICD=/opt/lavapipe/lvp_icd.json.
