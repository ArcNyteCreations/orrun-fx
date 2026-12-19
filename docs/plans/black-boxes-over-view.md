# Plan: black boxes over the app window (Vulkan viewport, Windows)

Status: **built 2026-12-19** (owner report: installed test build from main run 50412176313, "Floating boxes",
Obelisk 4090: solid black rectangles over the top bar, the view-mode leg and the bottom-right corner).

## Goal

The Stage's chrome (Ls, drawers, hint, pop-overs) always shows over the Vulkan viewport on Windows, and the start
screen shows whole over it. No black boxes.

## Cause (found)

`vk/surface.py` gives the swapchain its own native child window (`_Native`, `WA_NativeWindow`). Qt's default
(`AA_DontCreateNativeWidgetSiblings` off) then makes **every sibling** of that window native too, including ones made
later: the Stage's `GlassL`s, drawers, hint, Ctrl+K box, edit boxes, and up the tree every sibling of the canvas's
ancestors (docks, the start screen). Seen on the owner's running app (window capture) and reproduced on Linux
(offscreen and xcb): 40+ native widgets where the design wants 5.

The canvas's children paint nothing on screen (`chrome.py` `_Hide`; the GPU draws them in the frame). As native
windows stacked over the swapchain, each showed whatever Qt's backing store held at its place: black (nothing
painted) or the start screen's picture. Which rectangles turned black depended on what Qt had flushed, hence the
patchy boxes. The start screen, a child of the main window, showed only in strips.

## Scope

- `surface.py`: `keep_siblings_alien()` sets `AA_DontCreateNativeWidgetSiblings` before the native surface is made;
  `stray_native_windows(canvas)` lists native widgets nobody asked for (the check).
- `main_window.show_start_screen`: over a viewport that composes its children, the start screen is a native window
  (marked `NATIVE_OVERLAY`), so it sits above the swapchain.
- Clicks: the chrome is alien again, as designed; real clicks reach it through `_Native`'s `HTTRANSPARENT` (the
  4090 gate's real click checks this).

## Out of scope

- The chrome's look and the glass compositor (unchanged).
- Classic layout and the GL viewport (no native surface there).

## Acceptance

1. `tests/app/test_vk_native_windows.py` (CPU, hosted CI, lavapipe): canvas children made before and after the
   surface stay alien; the real Stage window with drawer + Ctrl+K + start screen has no stray native window; the start
   screen is native; the checker reports a native sibling (fails without the fix: verified).
2. Windows hosted: same check on real HWNDs (`QT_QPA_PLATFORM=windows` subprocess, EnumChildWindows == 2), skipped
   only where no desktop exists.
3. 4090 gate (`vk_gate.py`, Obelisk-2, swapchain): new `native_windows` gate (no stray native widgets, start screen
   is the HWND under its card) and the existing real click still reaches the Wire button.
