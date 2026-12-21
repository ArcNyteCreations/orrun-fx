---
name: modeling-m3
description: Read for character sculpt (M3) design decisions
---
Status: merged (PR 455, 2026-12-15)
- Strokes stored, not results; body layers replay on the body AT REST, posing never replays; correctives keyed by driver joint angle.
- Code: src/orrunfx/sculpt/, core/sculpt_nodes.py, app/sculpt_mode.py, docs/SCULPT_MODE.md.
- Gotchas: set_node_param takes name=; EXTERNALS register must setdefault; CI ty ratchet needs 0 diagnostics in new files; QTimer.singleShot(ms, obj, fn) rule.
- Open: 60 fps 2M-brick gate is a GPU nightly.
