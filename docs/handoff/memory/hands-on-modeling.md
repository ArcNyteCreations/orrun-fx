---
name: hands-on-modeling
description: Read for modeling/rig track decisions M0-R2a and open owner wishes
---
Status: merged M0 (350), M1 (364), R1 (367), R2a (376) (2026-12-15)
- Core idea: hand edits = one Field Edit node of ops on NAMED features (hull.+z); re-applied on upstream change. Modes Object/Edit/Sculpt/Rig; selection colour Blender orange #FF6200 (own token).
- Phase order decided: M1 -> R1 -> M2 -> R2a -> M3 -> R2b -> R3 -> M4. R3 creature plan editor has no design yet.
- Gotchas: new nodes need a `summary` sentence + ORRUNFX_UPDATE_NODE_CONTRACT=1; menu items Title Case; no QColor(numbers) in app/; local ruff differs from CI; never `ruff format src/`.
- OWNER WISH 2026-12-16: procedural photoreal WELDING brush (research data first); goes in a later sculpt/M4 phase PR.
- Owner rule: no mockup-only decisions; the doc "Decisions" section wins.
