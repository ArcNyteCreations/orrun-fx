---
name: breast-tissue
description: Read before building flesh/breast tissue or cloth-to-flesh coupling
---
Status: open spec, not built (2026-12-21)
- Spec doc exists (Claude Doc, not in repo); not yet approved/built. Build ~6-9 agent days, one PR, after breast graft decision + field A/B, starting from main and after rig foundation PR 594.
- Today: body is a one-way cloth collider; flesh solver has no volume preservation, per-region stiffness, breast mass or skin self-contact. Step 1: move flesh solver out of old splatchar pkg into orrunfx.
- Model (Mira et al. arXiv 1811.10221): neo-Hookean tissue 0.2-0.3 kPa nu 0.49, skin 4 kPa 2 mm, fascia 120 kPa, muscle 10 kPa, tension-only ligaments 100-120 kPa, sliding friction 0.1.
- Gates: nipple vertical ROM (Norris 2020) walk 3.6/2.6/1.4 cm, run 6.7/4.6/2.7 (bare/low/high support); bra pressure 2.4-4.7 kPa, contact cap 8 kPa; smoothness gate ("not a sack of marbles").
- Owner rules 2026-12-21: plausible-first with sliders whose defaults come from the imported part; size capped at 36G; controls size/firmness/support/bounce/travel cap.
- Interface agreed with cloth: flesh publishes BodySurface x,v per substep; cloth returns BodyContact (p Pa, f, mask) with 1-substep lag. No ZOZO alternation: tight garments on the unified Slang cloth solver; ZOZO loose garments only.
- PR 586 merged 2026-12-21: cloth side on main (deforming collider, body_forces(), take_turns). 8 kPa cap and strap-dent gate left to flesh solver.
