# SPDX-License-Identifier: GPL-3.0-or-later
"""Orrastra Render on Slang: the path tracer core on hardware ray tracing (Vulkan ships; the same shaders compile
for D3D12, and lavapipe is the software fallback). The Warp renderer it was ported from is retired (its pictures are
frozen in tests/data/warp_ref). ``render_picture`` is the one off-screen call for thumbnails, playblast, the glass stage and
agent screenshots. ``FilmRenderer`` is the film path (meshes, lamps, emissive lights, subsurface and skin, relief,
hero instances, volumes, light passes) for full scenes."""
from .backend import Backend, pick as pick_backend
from .film import FilmRenderer
from .renderer import BUF, SlangRenderer, drop_device, make_device, render_picture, shared_device

__all__ = ["BUF", "Backend", "FilmRenderer", "pick_backend", "SlangRenderer", "drop_device", "make_device",
           "render_picture", "shared_device"]
