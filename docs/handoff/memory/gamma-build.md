---
name: gamma-build
description: Read for Gamma UI phases 1-7 decisions and testing gotchas
---
Status: merged (PRs 333, 340, 356, 358, 359, 424; 2026-12-15)
- Tokens: latched = grey #3A444C + amber square; cyan = live data only; focus = amber ring. Two L bars fixed at screen edges (non-negotiable). Lens never opens on selection; tool shelf fly-out; Light mode uses pale blue glass (owner reversed "glass never light"). View modes Wire/Solid/X-ray/Heatmap/Color/Debug/Lit; fluid colour periwinkle #8BB3FF. GammaStyle (QProxyStyle over Fusion) replaced QSS painting.
- Owner: wants real obsidian/glass, hates flat gradients; show shots at 2x (QT_SCALE_FACTOR=2).
- Gotchas: Windows lacks Rajdhani/JetBrains Mono (wider fallback); several MainWindow tests in one pytest process abort (run each id separately); resize after show(); a Python exception in a QStyle override segfaults (wrap in _safe).
- Not done: sculpt brush icon shelf.
