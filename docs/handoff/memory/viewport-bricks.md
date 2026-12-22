---
name: viewport-bricks
description: Read for viewport-from-bricks decisions and software-GL rules
---
Status: merged (PR 405, 2026-12-15); viewport later moves to Slang/Vulkan
- Owner: no mesh preview in the viewport; mesher only for export. GL view traces brick stores (one shader for Solid/Wire/X-ray/Lit).
- Owner 2026-12-15: viewport moves to Slang on Vulkan before rc.1; no-GPU fallback = Mesa lavapipe; PR 405 was the last GL work.
- No GL 3.3: software GL via component mesa-llvmpipe (mesa-dist-win build). Windows Qt opengl32sw is GL 3.0 only. CI sets QT_QPA_PLATFORM=offscreen (no GL): GL tests need "windows".
- Known gaps: Solid lost per-part colours and Inside rings; normal noise with cavity on 8-bit bricks.
