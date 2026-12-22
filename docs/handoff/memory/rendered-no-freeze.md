---
name: rendered-no-freeze
description: Read if the window freezes when opening the Rendered view
---
Status: merged (PR 543, 2026-12-19)
- KEY FACT: SlangPy device.wait() holds the GIL, so a GPU wait on ANY thread freezes the window. Poll device.is_submit_finished(id) or wait via ctypes (GIL released).
- Cause: Rendered built the renderer twice on the GUI thread with warm waits; liquid surface on GUI thread; FilmPreview pickled scene synchronously; no frame pacing; shared device had no shader cache.
- Fix: RenderedView.scene_spec/_start/_prepared/_adopt (worker via UiResults, status line, Esc cancels), vram_shortfall (nvidia-smi), SlangViewport(wait=False), FilmPreview writer thread, shader cache, app/stall_log.py (logs/stall.log after 20 s, ORRUNFX_STALL_S).
- Left: renderer construction (BLAS, light-cache readback) still waits briefly on GUI thread. If a freeze is reported again, ask for logs/stall.log from %LOCALAPPDATA%\orrun-fx\logs.
- render_to_image stays synchronous (sync=True). Plan: docs/plans/rendered-no-freeze.md.
