# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures drawn into a Vulkan frame: the Qt panels that lie over a canvas (``chrome.py`` paints them), back to front.

One ``compose`` call per frame, after the canvas drew its own content into the target. A picture is premultiplied RGBA8;
only its inked tiles are drawn. The shader is ``shaders/pictures.slang``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHADER = Path(__file__).with_name("shaders") / "pictures.slang"
PICTURE_TILE = 32  # pictures are drawn as runs of inked 32 px tiles (an L's picture is mostly empty box)


@dataclass
class Picture:
    texture: object  # RGBA8, premultiplied
    rect: tuple[float, float, float, float]  # where it goes (frame pixels)
    tiles: np.ndarray | None = None  # (n, 4) its inked parts, in its own pixels (None: all of it)


class PictureCompositor:
    """Draws pictures into a frame. One per canvas, made on the canvas's device."""

    def __init__(self, device):
        import slangpy as spy

        self.spy = spy
        self.dev = device
        self._pipes: dict = {}
        self._keep: list = []
        self.last: dict = {}  # what the last compose drew (tests, diagnostics)

    def _pipeline(self, fmt):
        pipe = self._pipes.get(fmt)
        if pipe is None:
            spy = self.spy
            over = {"src_factor": spy.BlendFactor.one, "dst_factor": spy.BlendFactor.inv_src_alpha}
            pipe = self._pipes[fmt] = self.dev.create_render_pipeline(
                program=self.dev.load_program(str(SHADER), ["picture_vs", "picture_fs"]),
                input_layout=self.dev.create_input_layout(input_elements=[], vertex_streams=[]),
                primitive_topology=spy.PrimitiveTopology.triangle_list,
                targets=[{"format": fmt, "enable_blend": True, "color": over, "alpha": over}],
                rasterizer={"cull_mode": spy.CullMode.none})
        return pipe

    def compose(self, enc, target, pictures: list[Picture]) -> None:
        """Draw ``pictures`` (back to front) over ``target``, a render target."""
        spy = self.spy
        self._keep.clear()
        w, h = target.width, target.height
        self.last = {"pictures": len(pictures), "picture_px": 0}
        if not pictures:
            return
        rp = enc.begin_render_pass({"color_attachments": [{"view": target.create_view({}), "load_op": spy.LoadOp.load,
                                                           "store_op": spy.StoreOp.store}]})
        state = {"viewports": [spy.Viewport({"x": 0.0, "y": 0.0, "width": float(w), "height": float(h),
                                             "min_depth": 0.0, "max_depth": 1.0})],
                 "scissor_rects": [spy.ScissorRect({"min_x": 0, "min_y": 0, "max_x": w, "max_y": h})]}
        for pic in pictures:
            x0, y0, x1, y1 = (float(v) for v in pic.rect)
            t = (np.asarray(pic.tiles, np.float32).reshape(-1, 4) if pic.tiles is not None
                 else np.array([[0, 0, x1 - x0, y1 - y0]], np.float32))
            if x1 <= x0 or y1 <= y0 or not len(t):
                continue
            t = t + np.array([x0, y0, x0, y0], np.float32)
            buf = self.dev.create_buffer(element_count=len(t), struct_size=16, data=t,
                                         usage=spy.BufferUsage.shader_resource)
            self._keep.append(buf)
            self.last["picture_px"] += int(np.sum((t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])))
            b = spy.ShaderCursor(rp.bind_pipeline(self._pipeline(target.format)))["L"]
            b["img"] = pic.texture
            b["rect"] = spy.float4(x0, y0, x1, y1)
            b["frame"] = spy.float2(w, h)
            b["tiles"] = buf
            rp.set_render_state(state)
            rp.draw({"vertex_count": 6 * len(t)})
        rp.end()
