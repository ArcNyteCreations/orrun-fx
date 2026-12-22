---
name: slang-viewport
description: Read before changing the Vulkan Qt viewport, GPU glass or overlays
---
Status: merged (PRs 443, 466, 484, 540; 2026-12-19)
- Code: renderer orrunrender/slang/ (rt.slang, rt_update, post, realtime.py, viewport.py); app src/orrunfx/app/vk/ (surface.py VkSurfaceWidget with native child swapchain, chrome.py, glass.py/.slang GPU glass, text.py glyph atlas, rendered.py, viewport.py). Shared glass tokens: app/glass_tokens.py.
- Gates: 4090 Rendered 1080p ~4.4 ms; glass warm ~0.06 ms on Obelisk desktop runner. Real-click gate needs a logged-in desktop: runner obelisk-2 runs as a logon task, not a service (services cannot open windows).
- Bug found by gate: native swapchain HWND swallowed mouse input; fix WM_NCHITTEST -> HTTRANSPARENT.
- Black boxes (PR 540): Qt makes siblings of the native widget native; fix surface.keep_siblings_alien(); any new overlay over the VK view outside it must be native or a child; check stray_native_windows().
- Gotchas: calling C++ update() on Stage parts every frame causes recapture loops; pop-overs go in main_window.overlay_parent().
- Runner note: scheduled watchdog restarts stopped runners; to keep one off set the service Disabled. Obelisk (i9-14900KF) had repeated unexpected shutdowns: suspect hardware.
- Follow-up: sculpt_bricks hook (dirty Morton keys) -> partial atlas uploads.
