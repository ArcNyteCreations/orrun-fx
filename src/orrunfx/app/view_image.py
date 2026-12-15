# SPDX-License-Identifier: GPL-3.0-or-later
"""The one way to get a picture of the viewport: thumbnails, playblast frames, agent screenshots, the start
screen's backdrop and the glass stage all ask here instead of duck-testing ``grabFramebuffer``.

A GPU viewport draws into a native surface that ``QWidget.grab`` can't see (it comes back black), so a viewport
offers its own picture:

- ``render_to_image(width=None, height=None) -> QImage``: the frame as the user sees it, at the widget's size
  or the size asked for (the Vulkan viewport renders it off screen through ``orrunrender.slang.render_picture``
  and the same overlays);
- ``grabFramebuffer() -> QImage``: the OpenGL viewport's last frame;
- otherwise the widget is painted by Qt and ``grab()`` sees it (the software viewport).

``pushes_frames(viewport)`` says whether the viewport hands each new frame to a ``backdrop_sink`` callable
itself (the glass stage then takes those copies instead of grabbing on a timer)."""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QWidget


def view_image(viewport: QWidget, width: int | None = None, height: int | None = None) -> QImage:
    """The viewport's picture as a QImage (at ``width`` x ``height`` when the viewport can render to a size;
    otherwise its own size, for the caller to scale)."""
    render: Callable[[int | None, int | None], QImage] | None = getattr(viewport, "render_to_image", None)
    if render is not None:
        return render(width, height)
    grab_fb: Callable[[], QImage] | None = getattr(viewport, "grabFramebuffer", None)
    if grab_fb is not None:
        return grab_fb()
    return viewport.grab().toImage()


def pushes_frames(viewport: QWidget) -> bool:
    """True when the viewport calls ``viewport.backdrop_sink(image)`` with each frame it draws."""
    return bool(getattr(viewport, "pushes_frames", hasattr(viewport, "grabFramebuffer")))
