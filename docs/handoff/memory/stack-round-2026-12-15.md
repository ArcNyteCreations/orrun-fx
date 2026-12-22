---
name: stack-round-2026-12-15
description: Read for language/tech-stack decisions (Python, Rust, Slang, Qt)
---
Status: merged/decided (2026-12-15)
- Keep Python + PySide6 shell, Python + MCP API, Warp + Newton sims. Mojo NOT now (no native Windows, no RT/graphics API); recheck when native Windows ships, pilot one solver at most.
- Brick core moved to Rust (done). Renderer = Slang + Vulkan; rc.1 held for Slang (owner 2026-12-15). Software fallback = lavapipe. No Rust/ash host (SlangPy is host). Vulkan only shipping API; sims out of process on Warp/Newton are NOT temporary (NVIDIA-only tripwire).
- UI: Qt shell + GPU canvases (node editor first, gated on scale measurement; later curve editor/dope sheet). Do not re-raise dropping Qt unless judges' SUMMARY triggers fire (drop-Qt costs 70-130 agent days). In-view glass drawn in the Vulkan pass; Qt reskin built together with Vulkan viewport. Node editor: Qt + 6 fixes gives flat 1k-50k; reopen GPU canvas if zoom <30 fps at 10k.
- Temp-tech audit (7 changes approved): no Warp render AOT kernels, freeze Warp as oracle, GPU text = hinted glyph atlas (MSDF only large/rotated), no CUDA-Vulkan interop.
- Owner rule: NO weeks-long spikes; cost plans in agent hours/days (one person driving the AI).
- Reports: project files orrun-fx/judges/2026-12-15/stack/ (not in repo).
