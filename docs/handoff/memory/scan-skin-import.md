---
name: scan-skin-import
description: Read for the scan-to-skin importer code map and open PR
---
Status: open, PR owed (branch 12haur, 2026-12-18)
- Code: character/scan_skin.py, core/scan_skin_nodes.py (scan_skin_import, skin_adjust), commands field_import_scan / field_skin_adjust, File > Import Scanned Skin, tests/character/test_scan_skin.py. head_check.py to be pointed at scan_skin.py after its PR merges.
- One PR after the skin-detail PR merges. Hair is a sidecar (hair_cov.npz), age patches per brick.
- Test hook ORRUNFX_SCAN_SKIN_GRID=coarse. Shots test tests/app/scan_skin_shots.py; was dispatched on the owner's PC.
- Overlaps import-base (PR 585 moved parts of this); check what already landed.
