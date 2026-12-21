---
name: neural-bricks
description: Read for why neural SDF shape codes are parked
---
Status: parked (decision 2026-12-15; branch x8jvba was a test only, no PR)
- Test of neural SDF codes + neural colour tiles vs u8 bricks / BC tiles on 4090 (helmet 81k bricks; u8 zstd only 166 B/brick).
- Result: neural per-ray decode 22-42x slower than u8 even with coopvec; edges 3-4.6 cells off; 0.5-2% sign flips. Shape codes stay parked: never per-ray neural SDF.
- Revisit only if VRAM/disk is the binding limit (tens of millions of bricks), and then as load-time decode / streaming storage.
- Colour: NTC beat half-res BC but not BC full (+1 dB per size step). Owner decided texture NTC only, as a low-memory tier after the Slang port (became neural-textures).
- Gotchas: slangpy dispatch needs vars={...} for globals; lavapipe lacks cooperative vectors; download.pytorch.org blocked in cloud container.
