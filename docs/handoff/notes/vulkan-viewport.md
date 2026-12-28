# Vulkan viewport (Slang, in the Qt shell)

Phase "Renderer: Slang viewport" (2026-12-15). Code: `src/orrunfx/app/vk/`. Gate: `tests/app/vk_gate.py` on the
local 4090 (workflow `vk-viewport.yml`); lavapipe tests: `tests/app/test_vk_viewport.py`, `tests/app/test_vk_panels.py`.

## How a frame is made

1. `VkSurfaceWidget` (surface.py) is an ordinary (alien) Qt widget with one native child, `_Native`
   ("vkNativeSurface"), that owns the swapchain. The native child is lowered under every other child and is
   transparent for the mouse, so clicks reach the Qt widgets "over" the view. `update()` on the canvas asks for a
   frame (a zero timer); the canvas is never painted by Qt in swapchain mode. Without a surface (Qt's offscreen
   platform, CI) the native child is hidden and Qt paints the read-back frame (`present_mode == "readback"`).
2. `VulkanViewport.encode_frame` (viewport.py) records the view mode: raster.py (meshes, lines, sprites, surfels,
   grid), field_view.slang (bricks traced directly, every mode), film.py (Lit), rendered.py (Rendered = Orrun
   Render's `SlangViewport`: FR4 caches + denoiser, FR5 LOD), solid_fx.slang (cavity, outline), text.py (labels).
3. `_compose_chrome` copies the frame and draws the canvas's Qt children over it: chrome.py captures a changed child
   with `QWidget.render` (the `_Hide` graphics effect keeps it off screen otherwise) while `stage.glass.paint_glass`
   records its glass shapes into `GPU_GLASS`; glass.py draws the glass (dual-Kawase blur, a GPU luminance probe,
   polygon SDF rim/facets/glint/bed) and then the picture.

## Rules that keep it fast

- Never call `update()`/`setIcon()`/`updateGeometry()` on a Stage part every frame when nothing changed: every
  repaint of a child is a capture and a new frame (the play button did this; fixed).
- Pop-overs that float over the window go in `MainWindow.overlay_parent()` (inside the Vulkan view).
- Restacking code must skip the native child (`objectName() == "vkNativeSurface"`).
- `render_to_image(w, h)` is the picture without the Stage glass; `chrome=True` adds it (widget size only).

## Text

`text.py`: Qt shapes the text (`QTextLayout`), each glyph is rasterised once by Qt (`drawGlyphRun`, hinted, exact
device pixel size) into an R8 atlas and drawn at whole device pixels; 18 px and up or rotated text uses an SDF
atlas. `TextPainter` accepts the QPainter calls the view's labels use, so label code is shared with the GL view.
Text input and screen readers use the real Qt widgets (they stay in the widget tree at their real places).
