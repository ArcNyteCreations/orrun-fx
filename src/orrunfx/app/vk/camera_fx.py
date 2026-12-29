# SPDX-License-Identifier: GPL-3.0-or-later
"""The view through a camera, after the scene is drawn: its background picture, the focus highlight and the quick depth of field
(shaders/camera_fx.slang)."""

from __future__ import annotations

import math

import numpy as np

from ..shot_view import SHARP
from . import programs


def picture_map(g: dict, picture: tuple[int, int], frame: tuple[float, float]) -> tuple[tuple[float, ...], tuple[float, float]]:
    """(2x2 matrix, offset) from a place in the camera's frame (0..1, less 0.5) to the background picture's uv less 0.5."""
    fw, fh = frame
    pr, fr = picture[0] / picture[1], fw / fh
    if g["picture_fit"] == "stretch":
        w, h = 1.0, 1.0
    elif (g["picture_fit"] == "fit") == (pr >= fr):  # as wide as the frame
        w, h = 1.0, fr / pr
    else:
        w, h = pr / fr, 1.0
    k = 1.0 / g["picture_scale"]
    a = math.radians(g["picture_turn"])
    c, s = math.cos(a), math.sin(a)
    sx, sy = (-1.0 if g["picture_flip_x"] else 1.0) * k / w, (-1.0 if g["picture_flip_y"] else 1.0) * k / h
    # turned on the screen, so in pixels: frame share -> pixels -> turned -> share of the picture
    return (sx * c, sx * s / fr, -sy * s * fr, sy * c), (g["picture_x"], -g["picture_y"])


class CameraFx:
    @property
    def kernel(self):
        """The pass's program; None while it is being made."""
        return programs.of(self.dev).get(("compute", "camera_fx.slang", "camera_fx"))

    def __init__(self, device):
        import slangpy as spy

        self.spy, self.dev = spy, device
        self.smp = device.create_sampler(min_filter=spy.TextureFilteringMode.linear, mag_filter=spy.TextureFilteringMode.linear)
        self._tmp = None
        self._picture: tuple = (None, None)

    def _texture(self, picture):
        if self._picture[0] is not picture or self._picture[1] is None:
            spy = self.spy
            a = np.zeros((1, 1, 4), np.uint8) if picture is None else np.ascontiguousarray(picture)
            self._picture = (picture, self.dev.create_texture(format=spy.Format.rgba8_unorm, width=a.shape[1], height=a.shape[0],
                                                             usage=spy.TextureUsage.shader_resource, data=a))
        return self._picture[1]

    def _spare(self, like, name: str = "_tmp"):
        had = getattr(self, name, None)
        if had is None or (had.width, had.height) != (like.width, like.height):
            U = self.spy.TextureUsage
            had = self.dev.create_texture(format=like.format, width=like.width, height=like.height,
                                          usage=U.unordered_access | U.shader_resource | U.copy_source | U.copy_destination | U.render_target)
            setattr(self, name, had)
        return had

    def keep(self, enc, col):
        """A copy of the frame so far (one eye of a 3D pair)."""
        out = self._spare(col, "_left")
        enc.blit(out, col)
        return out

    def both_eyes(self, enc, col, left, rect) -> None:
        """Red from the left eye's picture, green and blue from the right one's: for red cyan glasses."""
        spy, kernel, tmp = self.spy, self.kernel, self._spare(col)
        if kernel is None:
            return
        enc.blit(tmp, col)
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(kernel.pipeline))["X"]
            for k, v in {"color": col, "depth": self._no_depth(), "dst": tmp, "picture": left, "smp": self.smp, "view": spy.int4(*map(int, rect)),
                         "frame": spy.float4(0.0, 0.0, 1.0, 1.0), "to_uv": spy.float4(1.0, 0.0, 0.0, 1.0), "place": spy.float4(0.0, 0.0, 0.0, 0.0),
                         "tint": spy.float4(0.0, 0.0, 0.0, 0.0), "near": 0.1, "far": 1.0, "focus": 1.0, "apex": 0.0, "apex_out": 0.0, "sharp_px": 0.0,
                         "mode": 3, "pad": 0.0}.items():
                cur[k] = v
            cp.dispatch([int(rect[2]), int(rect[3]), 1])
        enc.blit(col, tmp)

    def _no_depth(self):
        if getattr(self, "_flat", None) is None:
            self._flat = self.dev.create_texture(format=self.spy.Format.r32_float, width=1, height=1, usage=self.spy.TextureUsage.shader_resource,
                                                 data=np.ones((1, 1), np.float32))
        return self._flat

    def draw(self, enc, cam, col, depth, rect, near: float, far: float, picture=None) -> None:
        """``picture``: (h, w, 4) uint8 sRGB, or None."""
        spy, kernel, g = self.spy, self.kernel, cam.view
        if kernel is None:
            return
        x0, y0, w, h = map(int, rect)
        self._spare(col)
        enc.blit(self._tmp, col)
        _x, _y, s = cam.fit(w, h)
        frame = cam.layout(w, h)
        m, at = picture_map(g, (picture.shape[1], picture.shape[0]), frame[2:]) if picture is not None else ((1.0, 0.0, 0.0, 1.0), (0.0, 0.0))
        mode = {"off": 0, "highlight": 1, "blur": 2}[g["sharp"]]
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(kernel.pipeline))["X"]
            for k, v in {"color": col, "depth": depth, "dst": self._tmp, "picture": self._texture(picture), "smp": self.smp,
                         "view": spy.int4(x0, y0, w, h), "frame": spy.float4(*frame), "to_uv": spy.float4(*m),
                         "place": spy.float4(*at, float(g["picture_strength"]), 0.0 if picture is None else 2.0 if g["picture_front"] else 1.0),
                         "tint": spy.float4(*SHARP[g["sharp_colour"]], 0.9), "near": float(near), "far": float(far), "focus": max(cam.focus(), 1e-4),
                         "apex": float(cam.blur(s)), "apex_out": float(cam.blur(s * cam.size[1] / frame[3])), "sharp_px": float(g["sharp_size"]),
                         "mode": mode, "pad": 0.0}.items():
                cur[k] = v
            cp.dispatch([w, h, 1])
        enc.blit(col, self._tmp)
