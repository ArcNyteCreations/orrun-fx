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

import functools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import glass_tokens as GT

SHADER = Path(__file__).with_name("shaders") / "glass.slang"
MAX_SLOTS = 512  # probe slots (glass shapes alive at once)
SHAPE_DTYPE = np.dtype([("box", "<f4", 4), ("tint", "<f4", 4), ("first", "<i4"), ("count", "<i4"), ("slot", "<i4"),
                        ("flags", "<i4"), ("band", "<f4"), ("px", "<f4"), ("glint_run", "<f4"), ("tri_first", "<i4")])
BLUR_CELL = 16  # the blur's footprint mask: one cell per 16x16 frame pixels
BLUR_REACH_PX = 96  # how far the dual-Kawase chain reads past a pixel (~80 px at 4 passes), as a margin
PICTURE_TILE = 32  # pictures are drawn as runs of inked 32 px tiles (an L's picture is mostly empty box)
GROW_PX = 2.0  # the drawn triangles reach this far past the outline (its anti-aliased edge)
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
    tiles: np.ndarray | None = None  # (n, 4) inked parts of the picture, picture pixels (None: all of it)


def grow(points: np.ndarray, by: float) -> np.ndarray:
    """A clockwise polygon moved outward by ``by`` px, edge by edge (stage.glass.inset_polygon, negated)."""
    p = np.asarray(points, np.float64)
    n = len(p)
    d = np.roll(p, -1, 0) - p
    ln = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([d[:, 1], -d[:, 0]], 1) / ln * by  # outward for clockwise-on-screen
    a = p + nrm
    out = np.empty_like(p)
    for i in range(n):
        p1, d1, p2, d2 = a[i - 1], d[i - 1], a[i], d[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            out[i] = p2
            continue
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        out[i] = p1 + d1 * t
    return out


def triangulate(points: np.ndarray) -> np.ndarray:
    """Ear clipping of a simple polygon (a few dozen points at most): (k, 3, 2) triangles."""
    p = [tuple(map(float, q)) for q in points]
    area = sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))
    sign = 1.0 if area > 0 else -1.0
    idx = list(range(len(p)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(q, a, b, c):
        return (sign * cross(a, b, q) >= 0) and (sign * cross(b, c, q) >= 0) and (sign * cross(c, a, q) >= 0)

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = p[i0], p[i1], p[i2]
            if sign * cross(a, b, c) <= 1e-9:
                continue  # reflex (or flat): not an ear
            if any(inside(p[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((a, b, c))
            idx.pop(k)
            break
        else:  # degenerate: fan the rest
            break
    for k in range(1, len(idx) - 1):
        tris.append((p[idx[0]], p[idx[k]], p[idx[k + 1]]))
    return np.asarray(tris, np.float32).reshape(-1, 3, 2)


@functools.lru_cache(maxsize=512)
def _grown(points: bytes) -> np.ndarray:
    """The triangles of a shape ((n, 2) float64) and its edge: worked out once, not every frame."""
    out = triangulate(grow(np.frombuffer(points).reshape(-1, 2), GROW_PX))
    out.flags.writeable = False
    return out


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
        self.stamps = None  # a timestamp query pool (4): blur, probe, shapes and pictures timed (the 4090 gate)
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
    def _levels(self, w: int, h: int) -> tuple[list, list]:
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
            self._blur["clear"] = True  # tiles skip most of each level: start them at zero, not at old memory
            self._blur["tiles"] = {}
        return lv

    def _pass(self, enc, kernel: str, src, dst, tiles=None) -> None:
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
            if tiles is None:
                tiles = self._all_tiles(dst.width, dst.height)
            buf, n = tiles
            b["tiles"] = buf
            cp.dispatch([8 * n, 8, 1])

    def _tile_buffer(self, t: np.ndarray):
        t = np.ascontiguousarray(t, np.int32).reshape(-1, 2)
        if not len(t):
            t = np.zeros((1, 2), np.int32)
        return self.dev.create_buffer(element_count=len(t), struct_size=8, data=t,
                                      usage=self.spy.BufferUsage.shader_resource), len(t)

    def _all_tiles(self, w: int, h: int):
        key = ("all", w, h)
        cache = self._blur.setdefault("tiles", {})
        if key not in cache:
            ty, tx = np.mgrid[0:(h + 7) // 8, 0:(w + 7) // 8]
            cache[key] = self._tile_buffer(np.stack([tx.ravel(), ty.ravel()], 1))
        return cache[key]

    @staticmethod
    def footprint(polys: list[np.ndarray], w: int, h: int) -> np.ndarray:
        """Which BLUR_CELL cells of a w x h frame the blur must fill: the polygons and the probe's 4x4 taps over
        each one's box, grown by BLUR_REACH_PX."""
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QBrush, QImage, QPainter, QPen, QPolygonF

        cw, ch = -(-w // BLUR_CELL), -(-h // BLUR_CELL)
        img = QImage(cw, ch, QImage.Format.Format_Grayscale8)
        img.fill(0)
        p = QPainter(img)
        p.setPen(QPen(Qt.GlobalColor.white, 2.0))  # partly covered cells count
        p.setBrush(QBrush(Qt.GlobalColor.white))
        for pts in polys:
            p.drawPolygon(QPolygonF([QPointF(float(x) / BLUR_CELL, float(y) / BLUR_CELL) for x, y in pts]))
            lo, hi = np.min(pts, 0), np.max(pts, 0)
            for k in range(16):  # glass.slang probe(): lerp(box.xy, box.zw, (x, y) + 0.5) / 4)
                t = lo + (hi - lo) * (np.array([k % 4, k // 4]) + 0.5) / 4.0
                p.drawPoint(QPointF(float(t[0]) / BLUR_CELL, float(t[1]) / BLUR_CELL))
        p.end()
        m = np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes()).reshape(ch, -1)[:, :cw] > 0
        k = -(-BLUR_REACH_PX // BLUR_CELL)
        for axis in (0, 1):  # dilate by k cells (max filter, separable)
            g = m.copy()
            for d in range(1, k + 1):
                g |= np.roll(m, d, axis) | np.roll(m, -d, axis)  # rolled-in edges are frame borders: harmless
            m = g
        return m

    def _level_tiles(self, mask: np.ndarray, w: int, h: int, dw: int, dh: int) -> np.ndarray:
        """The 8x8 tiles of a dw x dh level (of a w x h frame) over any marked cell."""
        sat = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int64)
        sat[1:, 1:] = mask.cumsum(0).cumsum(1)
        tx, ty = np.arange((dw + 7) // 8), np.arange((dh + 7) // 8)
        fx, fy = w / dw, h / dh
        c0x = np.clip((tx * 8 * fx // BLUR_CELL).astype(int), 0, mask.shape[1])
        c1x = np.clip(np.ceil((tx + 1) * 8 * fx / BLUR_CELL).astype(int), 0, mask.shape[1])
        c0y = np.clip((ty * 8 * fy // BLUR_CELL).astype(int), 0, mask.shape[0])
        c1y = np.clip(np.ceil((ty + 1) * 8 * fy / BLUR_CELL).astype(int), 0, mask.shape[0])
        hit = (sat[c1y][:, c1x] - sat[c0y][:, c1x] - sat[c1y][:, c0x] + sat[c0y][:, c0x]) > 0
        yy, xx = np.nonzero(hit)
        return np.stack([xx, yy], 1)

    def blur(self, enc, target, polys: list[np.ndarray] | None = None):
        """The target blurred: (half-res result, the coarsest level). With ``polys`` (frame-pixel polygons) only
        their footprint is filled: what the glass and its probe read."""
        w, h = target.width, target.height
        down, up = self._levels(w, h)
        if self._blur.pop("clear", False):
            for t in down + up:
                enc.clear_texture_float(t, clear_value=[0.0, 0.0, 0.0, 0.0])
        tiles: dict = {}
        if polys:
            key = (w, h, *(np.asarray(p, np.float64).tobytes() for p in polys))
            cache = self._blur.setdefault("tiles", {})
            if cache.get("mask_key") != key:  # the glass rarely moves: tiles kept while it holds still
                mask = self.footprint(polys, w, h)
                cache.clear()
                cache["mask_key"] = key
                cache["levels"] = {(t.width, t.height): self._tile_buffer(self._level_tiles(mask, w, h, t.width,
                                                                                             t.height))
                                   for t in down}
            tiles = cache["levels"]
        src = target
        for d in down:
            self._pass(enc, "kawase_down", src, d, tiles.get((d.width, d.height)))
            src = d
        for u in reversed(up):
            self._pass(enc, "kawase_up", src, u, tiles.get((u.width, u.height)))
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
        tris = []
        first = ntri = 0
        counts = []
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
            t = _grown(np.asarray(p, np.float64).tobytes())  # only the glass and its edge are shaded, not its whole box
            r["tri_first"] = ntri * 3
            tris.append(t.reshape(-1, 2))
            counts.append(len(t) * 3)
            ntri += len(t)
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
        tri_a = np.concatenate(tris).astype(np.float32) if tris else np.zeros((3, 2), np.float32)
        tri_buf = self.dev.create_buffer(element_count=len(tri_a), struct_size=8, data=tri_a,
                                         usage=spy.BufferUsage.shader_resource)
        self._keep += [shape_buf, pt_buf, tri_buf]
        half = coarse = None
        if self.stamps is not None:
            enc.write_timestamp(self.stamps, 0)
        if shapes and frost:
            half, coarse = self.blur(enc, target, [s.points for _, s in shapes])
        if self.stamps is not None:
            enc.write_timestamp(self.stamps, 1)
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
        if self.stamps is not None:
            enc.write_timestamp(self.stamps, 2)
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
        tile_px = 0.0
        for layer in layers:
            for _ in [s for s in layer.shapes if len(s.points) >= 3]:
                cur = spy.ShaderCursor(rp.bind_pipeline(self._pipeline("glass", target.format)))
                r = cur["R"]
                r["shapes"], r["pts"], r["probe"], r["tris"] = shape_buf, pt_buf, self._probe, tri_buf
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
                obs = GT.OBSIDIAN
                m["obs_on"] = 0.0 if light_glass or not tokens.get("obsidian.glass", True) else 1.0
                for k in ("dim", "body", "band", "reflect", "gloss", "streak", "shadow", "fresnel"):
                    m[f"obs_{k}"] = float(obs[k])
                m["blur"], m["smp"] = half, self._smp
                rp.set_render_state(state)
                rp.draw({"vertex_count": int(counts[si])})
                si += 1
            if layer.picture is not None:
                x0, y0, x1, y1 = (float(v) for v in layer.rect)
                t = (np.asarray(layer.tiles, np.float32).reshape(-1, 4) if layer.tiles is not None
                     else np.array([[0, 0, x1 - x0, y1 - y0]], np.float32))
                if x1 > x0 and y1 > y0 and len(t):
                    t = t + np.array([x0, y0, x0, y0], np.float32)
                    tbuf = self.dev.create_buffer(element_count=len(t), struct_size=16, data=t,
                                                  usage=spy.BufferUsage.shader_resource)
                    self._keep.append(tbuf)
                    tile_px += float(np.sum((t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])))
                    cur = spy.ShaderCursor(rp.bind_pipeline(self._pipeline("layer", target.format)))
                    lb = cur["L"]
                    lb["img"] = layer.picture
                    lb["rect"] = spy.float4(x0, y0, x1, y1)
                    lb["frame"] = spy.float2(w, h)
                    lb["opacity"] = float(layer.opacity)
                    lb["pad"] = 0.0
                    lb["tiles"] = tbuf
                    rp.set_render_state(state)
                    rp.draw({"vertex_count": 6 * len(t)})
        rp.end()
        if self.stamps is not None:
            enc.write_timestamp(self.stamps, 3)
        self.last = {"shapes": len(shapes), "layers": len(layers), "triangles": ntri, "picture_px": int(tile_px),
                     "blur_tiles": int(sum(n for k, (_b, n) in self._blur.get("tiles", {}).get("levels", {}).items()))}

    def stage_ms(self) -> dict | None:
        """GPU ms of the last compose's stages (``stamps`` set, after the frame was waited for)."""
        if self.stamps is None:
            return None
        t = self.stamps.get_timestamp_results(0, 4)
        return {"blur": round((t[1] - t[0]) * 1e3, 3), "probe": round((t[2] - t[1]) * 1e3, 3),
                "draw": round((t[3] - t[2]) * 1e3, 3), **getattr(self, "last", {})}
