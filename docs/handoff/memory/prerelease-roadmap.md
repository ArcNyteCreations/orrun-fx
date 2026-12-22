---
name: prerelease-roadmap
description: Read for rc.1 scope decisions and owner priorities
---
Status: open (rc.1 not tagged; decisions of 2026-12-14..18)
- Plan docs: docs/handoff/ROADMAP_FULL.md + PRE_RELEASE.md (the original plan; UI decisions in the Gamma bible win where they disagree). TRACKS.md is where to check new work against ("Held and dropped" list).
- Candidate 0.1.0-rc.1: versioned Windows-only installer as GitHub pre-release on the preview channel (not 1.0/LTS); scope exactly as PRE_RELEASE section 1.
- Owner decisions: renderer + unified field must be IN rc.1 (PRE_RELEASE 2.7; Cycles no longer the render path; characters on bricks; FR7 finger gate with owner blind A/B before tag); rc.1 held for Slang renderer. Renderer is top priority; node networks second. Ship unsigned.
- Sequence: green main + crash safety; version/release workflow, formats/API frozen, licences; deep judge round after the Gamma chain; all gates on the 4090 at one commit, then tag.
- Post-rc.1 roadmap item (owner 2026-12-16): "AI can drive the app" (MCP over the command layer, render-and-look loop, safe undo), assessment first.
- Later rulings: FR7 not a blocker (see fr7-gates); motion blur/OCIO, scene composition, finger gate are rc.1 blockers (roadmap-round-2026-12-18).
