---
name: modeling-m2
description: Read for why poly cages are optional (M2) and edit-mode gotchas
---
Status: merged (PR 434, 2026-12-15)
- Owner asked why edit with a poly cage at all; judges pivoted: field edits + field knife are the default; cage only via Convert to Cage (Alt+E 3).
- Cage promotion keeps the node id; Back to Parametric disables the cage op. Exit test tests/app/test_edit_parts.py.
- Gotchas: edge names are sorted text; cage bevel needs a straight creased edge between flats; GPU viewport under xvfb needs QT_QPA_PLATFORM=xcb; cages are not GPU-traceable.
