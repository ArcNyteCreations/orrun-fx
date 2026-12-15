# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma glass on the GPU: panels of glass and the pictures on them, drawn into a Vulkan frame.

Reusable by every Vulkan canvas (the 3D viewport now, the node editor's canvas next). The look and its numbers come
from ``glass_tokens`` (shared with the Qt style) and the colours from ``theme.TOKENS``; the shader is
``shaders/glass.slang``. One ``compose`` call per frame, after the canvas drew its own content into the target:

1. the target is blurred (dual Kawase: half resolution, ``BLUR_PASSES`` levels down and back up);
2. every glass shape's backdrop luminance is probed on the GPU, smoothed over frames and quantised, so the frost
   thickens over a bright shot (dark glass keeps text at 4.5:1) without ever shimmering; no read-back;
3. layer by layer, back to front: its glass shapes (polygon SDFs: anti-aliased chamfers, lit rim, facets, glint,
   text bed), then its picture (premultiplied; a Qt panel's contents, see ``chrome.py``).

A shape is ``GlassShape``: a clockwise polygon in frame pixels plus its tier, focus and bed. ``key`` keeps the
probe's smoothing with the same shape from frame to frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import glass_tokens as GT

SHADER = Path(__file__).with_name("shaders") / "glass.slang"
MAX_SLOTS = 512  # probe slots (glass shapes alive at once)
SHAPE_DTYPE = np.dtype([("box", "<f4", 4), ("tint", "<f4", 4), ("first", "<i4"), ("count", "<i4"), ("slot", "<i4"),
                        ("flags", "<i4"), ("band", "<f4"), ("px", "<f4"), ("glint_run", "<f4"), ("pad", "<f4")])
FOCUSED, BED, FROSTED, ADAPT, NEW = 1, 2, 4, 8, 16
FROST = {"chrome": "frost.chrome", "plate": "glass.plate", "drawer": "frost.drawer"}  # stage.glass.FROST


@dataclass
class GlassShape:
    points: np.ndarray  # (n, 2) frame pixels, clockwise on screen
    tier: str = "chrome"
    focused: bool = False
    bed: bool = True
    adapt: bool = True
    band: float = 6.0  # rim band, logical px
    key: object = None  # the same shape next frame keeps its probe smoothing

    def box(self) -> tuple[float, float, float, float]:
        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


@dataclass
class GlassLayer:
    shapes: list[GlassShape] = field(default_factory=list)
    picture: object = None  # an RGBA8 premultiplied texture, or None
    rect: tuple[float, float, float, float] = (0, 0, 0, 0)  # where the picture goes (frame pixels)
    opacity: float = 1.0


def material_colours(tokens: dict) -> dict:
    """The shader's colour block from the theme tokens (sRGB-encoded, as Qt blends them)."""
    def c(k, fallback="rgba(0, 0, 0, 0)"):
        return GT.rgba(str(tokens.get(k, fallback)))

    return {
        "top": c("glass.top"), "bottom": c("glass.bottom"), "fallback": c("glass.fallback"),
        "bed": c("glass.textbed"), "bed_worst": c("glass.textbed.worst"), "sheen": c("glass.sheen"),
        "rim_outer": c("rim.outer"), "rim_outer_shade": c("rim.outer.shade"), "rim_dark": c("rim.dark"),
        "rim_band": c("rim.band"), "rim_inner": c("rim.inner"), "rim_inner_focus": c("text.value"),
        "rim_glint": c("rim.glint"), "rim_bevel": c("rim.bevel"),
        "facet_lit": c("facet.lit"), "facet_lit_edge": c("facet.lit.edge"), "facet_lit_inner": c("facet.lit.inner"),
        "facet_shade": c("facet.shade"), "facet_shade_edge": c("facet.shade.edge"),
        "facet_shade_inner": c("facet.shade.inner"),
    }


class GlassCompositor:
    """Draws glass layers into a frame (see the module doc). One per canvas; made on the canvas's device."""

    def __init__(self, device):
        import slangpy as spy

        self.spy = spy
        self.dev = device
        self._kernels: dict[str, object] = {}
        self._pipes: dict = {}
        self._blur: dict = {}
        self._slots: dict = {}  # shape key -> probe slot
        self._free = list(range(MAX_SLOTS - 2, -1, -1))  # the last slot is scratch: shapes past the limit
        self._probe = device.create_buffer(
            element_count=MAX_SLOTS, struct_size=16, data=np.full((MAX_SLOTS, 4), -1.0, np.float32),
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
        self._smp = device.create_sampler(min_filter=spy.TextureFilteringMode.linear,
                                          mag_filter=spy.TextureFilteringMode.linear,
                                          address_u=spy.TextureAddressingMode.clamp_to_edge,
                                          address_v=spy.TextureAddressingMode.clamp_to_edge)
        self._keep: list = []
        self.last_ms = 0.0

    # -- programs ------------------------------------------------------------------------------------------------
    def _kernel(self, name: str):
        k = self._kernels.get(name)
        if k is None:
            k = self._kernels[name] = self.dev.create_compute_kernel(self.dev.load_program(str(SHADER), [name]))
        return k

    def _pipeline(self, kind: str, fmt):
        key = (kind, fmt)
        pipe = self._pipes.get(key)
        if pipe is None:
            spy = self.spy
            prog = self.dev.load_program(str(SHADER), [f"{kind}_vs", f"{kind}_fs"])
            src = spy.BlendFactor.one if kind == "layer" else spy.BlendFactor.src_alpha
            blend = {"enable_blend": True, "color": {"src_factor": src, "dst_factor": spy.BlendFactor.inv_src_alpha},
                     "alpha": {"src_factor": spy.BlendFactor.one, "dst_factor": spy.BlendFactor.inv_src_alpha}}
            pipe = self._pipes[key] = self.dev.create_render_pipeline(
                program=prog, input_layout=self.dev.create_input_layout(input_elements=[], vertex_streams=[]),
                primitive_topology=spy.PrimitiveTopology.triangle_list, targets=[{"format": fmt, **blend}],
                rasterizer={"cull_mode": spy.CullMode.none})
        return pipe

    # -- the blur ------------------------------------------------------------------------------------------------
    def _levels(self, w: int, h: int) -> list:
        key = (w, h)
        lv = self._blur.get("levels")
        if lv is None or self._blur.get("size") != key:
            spy = self.spy
            usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
            sizes = [(max(1, w >> (i + 1)), max(1, h >> (i + 1))) for i in range(GT.BLUR_PASSES)]
            down = [self.dev.create_texture(format=spy.Format.rgba16_float, width=a, height=b, usage=usage)
                    for a, b in sizes]
            up = [self.dev.create_texture(format=spy.Format.rgba16_float, width=a, height=b, usage=usage)
                  for a, b in sizes[:-1]]
            lv = self._blur["levels"] = (down, up)
            self._blur["size"] = key
        return lv

    def _pass(self, enc, kernel: str, src, dst) -> None:
        spy = self.spy
        k = self._kernel(kernel)
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
            b = cur["B"]
            b["src"] = src
            b["smp"] = self._smp
            b["dst"] = dst
            b["src_texel"] = spy.float2(1.0 / src.width, 1.0 / src.height)
            b["dst_texel"] = spy.float2(1.0 / dst.width, 1.0 / dst.height)
            b["dst_size"] = spy.int2(dst.width, dst.height)
            b["offset"] = float(GT.BLUR_OFFSET)
            b["pad"] = 0.0
            cp.dispatch([dst.width, dst.height, 1])

    def blur(self, enc, target):
        """The target blurred: (half-res result, the coarsest level)."""
        down, up = self._levels(target.width, target.height)
        src = target
        for d in down:
            self._pass(enc, "kawase_down", src, d)
            src = d
        for u in reversed(up):
            self._pass(enc, "kawase_up", src, u)
            src = u
        return src, down[-1]

    # -- shapes --------------------------------------------------------------------------------------------------
    def _slot(self, key, seen: set) -> tuple[int, bool]:
        seen.add(key)
        s = self._slots.get(key)
        if s is not None:
            return s, False
        if not self._free:  # more glass than slots: no smoothing for this one (scratch slot, new every frame)
            return MAX_SLOTS - 1, True
        s = self._slots[key] = self._free.pop()
        return s, True

    def compose(self, enc, target, layers: list[GlassLayer], *, px: float = 1.0, light=GT.LIGHT_DIR,
                frost: bool = True, tokens: dict | None = None, light_glass: bool = False) -> None:
        """Draw ``layers`` (back to front) over ``target`` (an RGBA8 render target that is also a shader resource)."""
        spy = self.spy
        self._keep.clear()
        if tokens is None:
            from ..theme import TOKENS as tokens
        shapes = [(li, s) for li, layer in enumerate(layers) for s in layer.shapes if len(s.points) >= 3]
        w, h = target.width, target.height
        seen: set = set()
        recs = np.zeros(max(1, len(shapes)), SHAPE_DTYPE)
        pts = []
        first = 0
        for i, (li, s) in enumerate(shapes):
            slot, new = self._slot(s.key if s.key is not None else ("anon", li, i), seen)
            p = np.asarray(s.points, np.float32).reshape(-1, 2)
            pts.append(p)
            r = recs[i]
            r["box"] = s.box()
            r["tint"] = GT.rgba(str(tokens.get(FROST.get(s.tier, "frost.chrome"), "rgba(0,0,0,0.5)")))
            r["first"], r["count"], r["slot"] = first, len(p), slot
            frosted = frost and s.tier != "plate"
            r["flags"] = (FOCUSED * s.focused) | (BED * s.bed) | (FROSTED * frosted) | (ADAPT * s.adapt) | (NEW * new)
            r["band"] = float(s.band) * px
            r["px"] = px
            bw, bh = r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]
            r["glint_run"] = min(180.0 * px, 0.45 * max(bw, bh))
            first += len(p)
        for k in [k for k in self._slots if k not in seen]:  # shapes gone: their slots come free
            self._free.append(self._slots.pop(k))
        if not layers:
            return
        pts_a = np.concatenate(pts).astype(np.float32) if pts else np.zeros((1, 2), np.float32)
        shape_buf = self.dev.create_buffer(element_count=len(recs), struct_size=SHAPE_DTYPE.itemsize,
                                           data=recs.view(np.uint8), usage=spy.BufferUsage.shader_resource)
        pt_buf = self.dev.create_buffer(element_count=len(pts_a), struct_size=8, data=pts_a,
                                        usage=spy.BufferUsage.shader_resource)
        self._keep += [shape_buf, pt_buf]
        half = coarse = None
        if shapes and frost:
            half, coarse = self.blur(enc, target)
        if half is None:  # no frost anywhere: any texture stands in (never sampled)
            half = coarse = self._levels(w, h)[0][0]
        if shapes:
            with enc.begin_compute_pass() as cp:
                cur = spy.ShaderCursor(cp.bind_pipeline(self._kernel("probe").pipeline))
                b = cur["S"]
                b["shapes"], b["pts"], b["probe"], b["coarse"], b["smp"] = shape_buf, pt_buf, self._probe, coarse, self._smp
                b["count"] = len(shapes)
                b["smooth"] = float(GT.PROBE_SMOOTH)
                b["steps"] = float(GT.PROBE_STEPS)
                b["light_glass"] = int(light_glass)
                b["frame"] = spy.float2(w, h)
                b["bed_lo"], b["bed_hi"] = float(GT.BED_ALPHA[0]), float(GT.BED_ALPHA[1])
                cp.dispatch([len(shapes), 1, 1])
        lx, ly = light
        n = max(1e-6, (lx * lx + ly * ly) ** 0.5)
        mat = material_colours(tokens)
        from ..stage.glass import MUTE_CEILING, MUTE_FLOOR_LIGHT, MUTE_SATURATION

        rp = enc.begin_render_pass({"color_attachments": [{"view": target.create_view({}), "load_op": spy.LoadOp.load,
                                                           "store_op": spy.StoreOp.store}]})
        state = {"viewports": [spy.Viewport({"x": 0.0, "y": 0.0, "width": float(w), "height": float(h),
                                             "min_depth": 0.0, "max_depth": 1.0})],
                 "scissor_rects": [spy.ScissorRect({"min_x": 0, "min_y": 0, "max_x": w, "max_y": h})]}
        si = 0
        for layer in layers:
            for _ in [s for s in layer.shapes if len(s.points) >= 3]:
                cur = spy.ShaderCursor(rp.bind_pipeline(self._pipeline("glass", target.format)))
                r = cur["R"]
                r["shapes"], r["pts"], r["probe"] = shape_buf, pt_buf, self._probe
                r["frame"] = spy.float2(w, h)
                r["light_glass"] = int(light_glass)
                r["shape"] = si
                r["bed_lo"], r["bed_hi"] = float(GT.BED_ALPHA[0]), float(GT.BED_ALPHA[1])
                r["pad0"] = r["pad1"] = 0.0
                m = cur["M"]
                for k, v in mat.items():
                    m[k] = spy.float4(*v)
                m["light"] = spy.float2(lx / n, ly / n)
                m["saturation"], m["ceiling"], m["floor_light"] = MUTE_SATURATION, MUTE_CEILING, MUTE_FLOOR_LIGHT
                m["refract_px"], m["refract_shift"] = float(GT.REFRACT_PX), float(GT.REFRACT_SHIFT)
                m["facet_w"] = float(tokens.get("facet.width", 5))
                m["blur"], m["smp"] = half, self._smp
                rp.set_render_state(state)
                rp.draw({"vertex_count": 6})
                si += 1
            if layer.picture is not None:
                x0, y0, x1, y1 = (float(v) for v in layer.rect)
                if x1 > x0 and y1 > y0:
                    cur = spy.ShaderCursor(rp.bind_pipeline(self._pipeline("layer", target.format)))
                    lb = cur["L"]
                    lb["img"] = layer.picture
                    lb["rect"] = spy.float4(x0, y0, x1, y1)
                    lb["frame"] = spy.float2(w, h)
                    lb["opacity"] = float(layer.opacity)
                    lb["pad"] = 0.0
                    rp.set_render_state(state)
                    rp.draw({"vertex_count": 6})
        rp.end()
