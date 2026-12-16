# SPDX-License-Identifier: GPL-3.0-or-later
"""Orrun Render on Slang: the path tracer core on hardware ray tracing (Vulkan ships; the same shaders compile
for D3D12, and lavapipe is the software fallback). It sits beside the Warp renderer (orrunrender.render) until it
reaches parity. ``render_picture`` is the one off-screen call for thumbnails, playblast, the glass stage and
agent screenshots."""
from .backend import Backend, pick as pick_backend
from .renderer import BUF, SlangRenderer, drop_device, make_device, render_picture, shared_device

__all__ = ["BUF", "Backend", "pick_backend", "SlangRenderer", "drop_device", "make_device", "render_picture", "shared_device"]
