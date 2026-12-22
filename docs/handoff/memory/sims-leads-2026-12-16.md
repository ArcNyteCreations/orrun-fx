---
name: sims-leads-2026-12-16
description: Verdicts on sim/tech leads researched 2026-12-16 (what not to adopt)
---
Status: research done (2026-12-16); nothing adopted
- ML Motion Inbetweener: GPLv3 code, CC BY-NC weights trained on non-commercial mocap. Cannot ship; park until a keyframe workflow exists and commercial-OK mocap is available.
- Pixar RenderMan 28 XPU: closed, paid; use only as a renderer parity bar. Not adoptable (free tools only).
- Insydium NeXus 2026.1: competitor bar (nxMPM, unified solvers). Dimforge Nexus (Rust, MIT/Apache) was rejected as the engine; usable as reference code. NEXUS arXiv paper (neural energy fields) has no code, no fit.
- Mixed MPM (Daviet 2026) lives in Newton (Warp) -> Slang port, later phase.
- Blender add-ons surveyed (Carnage Grains, GPL XPBD grains; Lithi, procedural rocks; MatPlus, material masks): behind our MPM or not sims. Ideas only: per-grain varied bond strength for chunky snow breakup (Stomakhin 2013 noise on stiffness); SDF-derived smart masks.
- Rule: free tools only; check weights licences (non-commercial = no).
