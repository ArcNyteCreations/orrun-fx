---
name: lighting
description: Read for lighting presets, lamps, sky, fog and god rays
---
Status: merged (PR 587, 2026-12-21)
- Origin: imported bodies rendered "plastic, bleached" because studio_look() was one small sun + grey sky.
- Shipped: 32 presets (Studio/Real world/Epic/Magical, subject-relative, `mood` exposure offset), lamps with full Blender settings, Blender 5 sky port, HDRI set, fog (even/height/patchy), Light verb card + stage lamp handles, scene format 19. Use Engine.apply_light_preset(name="portrait", subject=obj).
- Equiangular fog sampling (VOL_EQUI, only with volumes). Spot pick weighting by cone share REVERTED (film 2% off FR1): do not retry.
- AgX makes skin pale/waxy vs Standard; presets suggest Standard, global default unchanged.
- Check tool: tools/slang/lighting_check.py vs Cycles (8 cases pass, ratio 0.999-1.003, god rays 0.975).
- Owner rules: all light work in ONE PR; GPU runs pinned to MoonHome for this work.
- Possible follow-ups: punchier stage beams; L3 light filters, IES, portals.
