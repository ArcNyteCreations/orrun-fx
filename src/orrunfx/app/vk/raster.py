# SPDX-License-Identifier: GPL-3.0-or-later
"""The viewport's raster layer on Vulkan: meshes, thick lines, sphere sprites, the backdrop, the ground
grid and the traced field view, recorded into one render pass (SlangPy render pipelines, shaders in
``shaders/raster.slang`` and ``shaders/field_view.slang``).

The calls mirror what the GL viewport drew (``gl_viewport``: same looks, same view-mode rules), so the scene's
draw code reads the same on both. Vertex data is pulled from structured buffers: one pipeline per program and
render state draws any mesh. Arrays that stay the same objects between frames (a still mesh, a cooked field's
textures) are uploaded once (``keep``); the rest stream every frame.

Matrices: numpy row-major, OpenGL-style projections (``viewport.perspective``); ``vk_proj`` moves them to Vulkan's
0..1 depth. Targets: colour (rgba8, sRGB values as the GL view drew them), view-space normals (rgba16f: Solid's
cavity and outline), depth (d32).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SHADERS = Path(__file__).resolve().parent / "shaders"
COLOR_FORMAT = "rgba8_unorm"
NORMAL_FORMAT = "rgba16_float"
DEPTH_FORMAT = "d32_float"
KEEP_LIMIT = 64  # arrays kept on the GPU that the last two frames didn't draw (least recently drawn dropped first)
SAME_LIMIT = 1 << 18  # bytes: streamed arrays up to this size are compared with the last frame's before they go up again

_VK_DEPTH = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1]], np.float64)


def vk_proj(proj) -> np.ndarray:
    """An OpenGL projection (depth -1..1) as Vulkan's (depth 0..1); x and y stay (the pipeline keeps GL's y up)."""
    return _VK_DEPTH @ np.asarray(proj, np.float64)


@dataclass(frozen=True)
class State:
    """Fixed-function state of one draw (a pipeline per distinct state)."""

    blend: bool | str = False  # True: alpha blending, "add": additive, "over": what is drawn is already times its alpha
    depth_test: bool = True
    depth_write: bool = True
    cull: str = "none"  # none, back, front
    wire: bool = False  # triangles as their edges (GL's polygon mode LINE)
    bias: float = 0.0  # depth bias (GL's polygon offset): + pushes away, - pulls towards the eye
    normals: bool = True  # write the normal target
    depth_func: str = "less"


# name: (shader file, vertex entry, fragment entry)
PROGRAMS = {
    "bg": ("raster.slang", "bg_vs", "bg_fs"), "grid": ("raster.slang", "grid_vs", "grid_fs"),
    "mesh": ("raster.slang", "mesh_vs", "mesh_fs"), "sheet": ("raster.slang", "mesh_vs", "sheet_fs"),
    "sheet_traced": ("raster.slang", "mesh_vs", "sheet_traced_fs"),
    "picture": ("raster.slang", "picture_vs", "picture_fs"),
    "outline": ("raster.slang", "bg_vs", "outline_fs"),
    "sheets_over": ("raster.slang", "bg_vs", "sheets_over_fs"), "line": ("raster.slang", "line_vs", "line_fs"),
    "sphere": ("raster.slang", "sphere_vs", "sphere_fs"),
    "field": ("field_view.slang", "box_vs", "field_fs"),
    "sky": ("film.slang", "film_full_vs", "sky_fs"), "ground": ("film.slang", "ground_vs", "ground_fs"),
    "lit": ("film.slang", "film_mesh_vs", "lit_fs"), "depth": ("film.slang", "film_mesh_vs", "depth_fs"),
    "glass": ("film.slang", "film_mesh_vs", "glass_fs"),
    "sphere_shadow": ("film.slang", "film_sphere_vs", "sphere_shadow_fs"),
    "sphere_lit": ("film.slang", "film_sphere_vs", "sphere_lit_fs"),
    "tonemap": ("film.slang", "film_full_vs", "tonemap_fs"), "night": ("night_view.slang", "night_vs", "night_fs"),
    "falling": ("film.slang", "falling_vs", "falling_fs"), "haze": ("film.slang", "film_full_vs", "haze_fs"),
}
FILM_PROGRAMS = frozenset({"sky", "ground", "lit", "depth", "glass", "sphere_shadow", "tonemap",
                           "field", "sphere_lit", "falling", "haze"})
FIELD_COST = 40_000  # what tracing one field weighs against triangles, where a frame draws only so many (lamps.FRAME_TRIANGLES)
HOLD_NEW = 16  # fields out of sight whose bricks go to the card in one frame
EYE = np.eye(4)
OPAQUE = State()
OVERLAY = State(blend=True, depth_write=False, normals=False)
ON_TOP = State(blend=True, depth_test=False, depth_write=False, normals=False)


def _f4(v, w: float = 0.0):
    v = [float(x) for x in v]
    while len(v) < 3:
        v.append(0.0)
    return v[:4] if len(v) >= 4 else [*v, float(w)]


class Raster:
    """One device's raster programs, pipelines and kept buffers. ``begin`` a pass on a target, draw, ``end``."""

    def __init__(self, device):
        import slangpy as spy

        self.spy, self.dev = spy, device
        from . import programs

        self.programs = programs.of(device)
        self._pipes: dict[tuple, object] = {}
        self._kept: dict[str, tuple] = {}  # name -> (owner tuple, buffers...)
        self._now: dict[tuple, Any] = {}  # small streamed buffers of this frame, and of the one before, by what they hold
        self._before: dict[tuple, Any] = {}
        self._frames = 0
        self._drawn: dict[str, int] = {}  # kept arrays: the frame that drew them last
        self._frame_keep: list = []  # buffers streamed this frame (alive until the frame is submitted)
        self._frame_obj = None
        self._matcap = None
        self._matcap_key = None
        self._smooth = None  # the sampler of reference pictures
        self._empty = None
        self._no_paint: tuple | None = None  # what the field pass binds for a field without paint
        self.sampler = device.create_sampler(
            min_filter=spy.TextureFilteringMode.linear, mag_filter=spy.TextureFilteringMode.linear,
            address_u=spy.TextureAddressingMode.clamp_to_edge, address_v=spy.TextureAddressingMode.clamp_to_edge,
            address_w=spy.TextureAddressingMode.clamp_to_edge)
        self.rp = None
        self.enc: Any = None  # the open pass is part of this command encoder
        self._frame: dict = {}
        self.film_block: dict | None = None  # the Lit pass's G block (film.py), bound for its programs
        self._bound: tuple = ()  # the open pass's last draw: its pipeline, frame and film block, and the root they are bound to
        self._formats = ((), None)
        self.size = (1, 1)
        self.view = self.proj = self.view_proj = np.eye(4)
        self.eye = np.zeros(3)
        self.draws = 0
        self.triangles = 0  # mesh triangles drawn since someone set it to 0
        self.pick: Any = None  # copies -> the ones a lamp's shadow view sees, in place of the camera's choice (lamps.py)
        self.cull: np.ndarray | None = None  # a view-projection: meshes wholly outside it are not drawn (lamps.py)
        self.note: list | None = None  # while set, draws are written down here instead of drawn: what casts shadows
        self._boxes: dict[tuple, tuple] = {}  # (min, max) of kept meshes, by name and range, with their owner

    # -- resources ---------------------------------------------------------------------------------------------
    def _pipeline(self, prog: str, st: State):
        """The pipeline of a draw into the open pass; None while it is being made (the view is drawn again then)."""
        key = (prog, st, self._formats)
        pipe = self._pipes.get(key)
        if pipe is None:
            colours, depth = self._formats
            pipe = self._pipes[key] = self.programs.get(("raster", prog, st, tuple(f.name for f in colours), None if depth is None else depth.name))
        return pipe

    def buffer(self, data, dtype=np.float32, cols: int | None = None):
        """A structured buffer holding ``data`` for this frame, and for the next ones as long as they ask for the same."""
        a = np.ascontiguousarray(data, dtype)
        if cols is not None:
            a = a.reshape(-1, cols)
        if a.size == 0:
            a = np.zeros((1, cols) if cols else 1, dtype)
        if a.nbytes > SAME_LIMIT:
            b = self.dev.create_buffer(data=a, usage=self.spy.BufferUsage.shader_resource)
            self._frame_keep.append(b)
            return b
        key = (a.dtype.char, a.shape[1:], a.tobytes())
        b = self._now.get(key) or self._before.get(key)
        if b is None:
            b = self.dev.create_buffer(data=a, usage=self.spy.BufferUsage.shader_resource)
        self._now[key] = b
        return b

    def kept(self, name: str, owner: tuple, make):
        """Buffers made by ``make()`` (a tuple), kept while ``owner`` holds the same objects."""
        got = self._kept.get(name)
        self._drawn[name] = self._frames
        if got is not None and len(got[0]) == len(owner) and all(a is b for a, b in zip(got[0], owner, strict=True)):
            self._kept[name] = self._kept.pop(name)  # most recent last
            return got[1]
        bufs = make()
        self._kept.pop(name, None)
        self._kept[name] = (owner, bufs)
        while len(self._kept) > KEEP_LIMIT and self._drawn.get(old := next(iter(self._kept)), -9) < self._frames - 1:
            self.drop(old)
        return bufs

    def drop(self, name: str) -> None:
        self._kept.pop(name, None)
        self._drawn.pop(name, None)

    def static_buffer(self, data, dtype=np.float32, cols: int | None = None):
        a = np.ascontiguousarray(data, dtype)
        if cols is not None:
            a = a.reshape(-1, cols)
        if a.size == 0:
            a = np.zeros((1, cols) if cols else 1, dtype)
        return self.dev.create_buffer(data=a, usage=self.spy.BufferUsage.shader_resource)

    def _empty_bufs(self):
        if self._empty is None:
            self._empty = {
                "f3": self.static_buffer(np.zeros((1, 3))), "u": self.static_buffer(np.zeros(1), np.uint32),
                "f": self.static_buffer(np.zeros(1)), "f4": self.static_buffer(np.zeros((2, 4))),
            }
        return self._empty

    def _default_film(self) -> dict:
        """The Lit block for programs that read it outside Lit (the field view): no shadow, plain sky."""
        if getattr(self, "_film_default", None) is None:
            spy = self.spy
            sm = self.dev.create_texture(format=spy.Format.r32_float, width=1, height=1,
                                         usage=spy.TextureUsage.shader_resource, data=np.ones((1, 1), np.float32))
            self._film_default = film_block_defaults(spy, sm, self.shadow_sampler(), self.no_wet_map(), self.no_lamps())
        return self._film_default

    def no_lamps(self) -> dict:
        """The film block's lamp fields for a scene without lamps."""
        if getattr(self, "_no_lamps", None) is None:
            spy = self.spy
            one = self.static_buffer(np.zeros((8, 4)), cols=4)
            maps = self.dev.create_texture(type=spy.TextureType.texture_2d_array, format=spy.Format.r32_float, width=1,
                                           height=1, array_length=2, usage=spy.TextureUsage.shader_resource)
            self._no_lamps = {"lamp_n": 0, "lamp_least": 0.0, "lamp_side": 1.0, "lamp_rows": one, "lamp_views": one,
                              "lamp_maps": maps}
        return self._no_lamps

    def _noted(self, owner: tuple, *values) -> bool:
        """Write a draw down instead of drawing it, while ``note`` is set: the arrays it is made of and the rest."""
        if self.note is None:
            return False
        self.note.append((owner, values))
        return True

    def _outside(self, keep: tuple | None, pos, idx, first: int, count: int | None, model) -> bool:
        """Whether a kept mesh lies wholly outside ``cull``."""
        if self.cull is None or keep is None or not len(pos):
            return False
        key = (keep[0], first, count)
        got = self._boxes.get(key)
        if got is None or len(got[0]) != len(keep[1]) or any(a is not b for a, b in zip(got[0], keep[1], strict=True)):
            p = np.asarray(pos)
            if count is not None or first:
                rows = np.asarray(idx).ravel()[first:None if count is None else first + count] if idx is not None else \
                    slice(first, None if count is None else first + count)
                p = p[rows]
            if not len(p):
                return True
            if len(self._boxes) > 4096:
                self._boxes.clear()
            got = self._boxes[key] = (keep[1], p.min(0), p.max(0))
        lo, hi = got[1], got[2]
        c = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        q = c @ (self.cull if model is None else self.cull @ np.asarray(model, float)).T
        w = q[:, 3]
        return bool((q[:, 0] > w).all() or (q[:, 0] < -w).all() or (q[:, 1] > w).all() or (q[:, 1] < -w).all()
                    or (q[:, 2] > w).all() or (q[:, 2] < 0.0).all())

    def unseen(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Which of the boxes from ``lo`` to ``hi`` ((n, 3) each) lie wholly outside what this pass's camera sees."""
        pick = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], bool)
        q = np.where(pick[None], hi[:, None], lo[:, None]) @ self.view_proj[:, :3].T + self.view_proj[:, 3]
        x, y, z, w = np.moveaxis(q, -1, 0)
        return np.any([(o).all(1) for o in (x > w, x < -w, y > w, y < -w, z > w, z < 0.0)], axis=0)

    def no_wet_map(self):
        """The wet-ground map of a scene without weather."""
        if getattr(self, "_no_wet", None) is None:
            self._no_wet = self.dev.create_texture(format=self.spy.Format.rg32_float, width=1, height=1,
                                                   usage=self.spy.TextureUsage.shader_resource,
                                                   data=np.zeros((1, 1, 2), np.float32))
        return self._no_wet

    def shadow_sampler(self):
        if getattr(self, "_shadow_cmp", None) is None:
            spy = self.spy
            self._shadow_cmp = self.dev.create_sampler(
                min_filter=spy.TextureFilteringMode.linear, mag_filter=spy.TextureFilteringMode.linear,
                address_u=spy.TextureAddressingMode.clamp_to_edge, address_v=spy.TextureAddressingMode.clamp_to_edge,
                reduction_op=spy.TextureReductionOp.comparison, comparison_func=spy.ComparisonFunc.less_equal)
        return self._shadow_cmp

    def matcap(self, key, image) -> None:
        """Solid's MatCap sphere (an (h, w, 3) uint8 image), uploaded when it changes."""
        if self._matcap is not None and self._matcap_key == key:
            return
        spy = self.spy
        img = np.ascontiguousarray(image, np.uint8)
        rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
        self._matcap = self.dev.create_texture(format=spy.Format.rgba8_unorm, width=img.shape[1],
                                               height=img.shape[0], usage=spy.TextureUsage.shader_resource,
                                               data=np.ascontiguousarray(rgba))
        self._matcap_key = key

    # -- frame -------------------------------------------------------------------------------------------------
    def set_camera(self, view, proj, eye, light, lighting: int = 0, tint: float = 0.0, heat=None) -> None:
        """The camera (``proj`` OpenGL-style; the shaders see an orthographic one by eye.w), Solid's lighting (0 Studio, 1 MatCap, 2 Flat) and Heatmap's ramp."""
        spy = self.spy
        self.view = np.asarray(view, np.float64)
        self.proj = vk_proj(proj)
        self.view_proj = self.proj @ self.view
        self.eye = np.asarray(eye, np.float64)
        if self._matcap is None:
            self.matcap(None, np.full((2, 2, 3), 200, np.uint8))
        rot = np.eye(4)
        rot[:3, :3] = self.view[:3, :3]
        heat = np.zeros((2, 3)) if heat is None else np.asarray(heat, float)[:16]
        hs = np.zeros((16, 4), np.float32)
        hs[:len(heat), :3] = heat
        w, h = self.size
        self._frame = {
            "view_proj": spy.float4x4(self.view_proj.astype(np.float32)),
            "view": spy.float4x4(self.view.astype(np.float32)),
            "proj": spy.float4x4(self.proj.astype(np.float32)),
            "view_rot": spy.float4x4(rot.astype(np.float32)),
            "eye": spy.float4(*_f4(eye, float(abs(self.proj[3, 2]) < 0.5))), "light": spy.float4(*_f4(light)),
            "viewport": spy.float4(float(w), float(h), 1.0 / w, 1.0 / h),
            "lighting": int(lighting), "tint": float(tint), "heat_n": int(max(2, len(heat))), "pad0": 0.0,
            "heat": [spy.float4(*r) for r in hs], "matcap": self._matcap, "lin": self.sampler,
        }

    def begin(self, enc, color, normal, depth, clear=(0.0, 0.0, 0.0, 1.0), load: bool = False) -> None:
        """Start the pass on ``color`` / ``normal`` / ``depth`` textures (cleared unless ``load``)."""
        self.begin_targets(enc, [color, normal], depth, [clear, (0.0, 0.0, 0.0, 0.0)], load)

    def begin_targets(self, enc, colors, depth, clears=None, load: bool = False, clear_depth: bool | None = None,
                      layer: int | None = None):
        """Start a pass on any colour targets (none: depth only, a shadow map) and a depth target (or None;
        ``layer``: one of an array's)."""
        spy = self.spy
        self.enc = enc
        ref = colors[0] if colors else depth
        self.size = (ref.width, ref.height)
        self._bound = ()  # (the film block may be added to between passes)
        op = spy.LoadOp.load if load else spy.LoadOp.clear
        dop = op if clear_depth is None else (spy.LoadOp.clear if clear_depth else spy.LoadOp.load)
        clears = clears or [(0.0, 0.0, 0.0, 0.0)] * len(colors)
        under = {"depth_stencil_attachment": {"view": depth.create_view({}) if layer is None else depth.create_view(layer=layer, layer_count=1), "depth_load_op": dop, "depth_store_op": spy.StoreOp.store,
                                              "depth_clear_value": 1.0}} if depth is not None else {}
        self.rp = enc.begin_render_pass({
            "color_attachments": [{"view": c.create_view({}), "load_op": op, "store_op": spy.StoreOp.store,
                                   "clear_value": [float(v) for v in cl]} for c, cl in zip(colors, clears, strict=True)], **under})
        self._formats = (tuple(c.format for c in colors), depth.format if depth is not None else None)
        self._viewport = (0, 0, *self.size)
        self.clip: tuple[int, int, int, int] | None = None  # (left, top, right, bottom) px that draws stay inside
        self.draws = 0

    def set_viewport(self, x0: int, w: int, y0: int = 0, h: int | None = None) -> None:
        """Draw into a part of the target (Compare's side-by-side views, the views of several cameras)."""
        self._viewport = (int(x0), int(y0), int(w), self.size[1] if h is None else int(h))

    def end(self) -> None:
        if self.rp is not None:
            self.rp.end()
            self.rp = None

    def frame_done(self) -> None:
        """The frame was submitted and waited for: its streamed buffers can go."""
        self._frame_keep.clear()
        self._before, self._now = self._now, {}
        self._frames += 1

    # -- draws ---------------------------------------------------------------------------------------------------
    def _draw(self, prog: str, st: State, count: int, d: dict, extra_blocks: dict | None = None, parts=None) -> None:
        """``parts``: [(first vertex, vertices, first instance, instances)] instead of one draw of ``count``."""
        if count <= 0 or self.rp is None:
            return
        spy = self.spy
        pipe = self._pipeline(prog, st)
        if pipe is None:
            return
        film = (self.film_block or self._default_film()) if prog in FILM_PROGRAMS else None
        b = self._bound
        if b and b[0] is pipe and b[1] is self._frame and b[2] is film:
            cur, last = b[3], b[4]  # like the last draw but for its own block: the blocks they share are still in place
        else:
            cur = spy.ShaderCursor(self.rp.bind_pipeline(pipe))
            for k, v in self._frame.items():
                cur["F"][k] = v
            for k, v in (film or {}).items():
                cur["G"][k] = v
            last = {}
            self._bound = (pipe, self._frame, film, cur, last)
        e = self._empty_bufs()
        dd = cur["D"]
        full: dict[str, Any] = {"model": EYE, "base": (1, 1, 1, 1), "tint": (1, 1, 1, 1), "foam": (0, 0, 0, 0),
                "extra": (0, 0, 0, 0), "centre": (0, 0, 0, 0), "first": 0, "indexed": 0, "stripes": 0, "flags": 0,
                "lighting_override": 0, "alpha": 1.0, "fine": 0.0, "pos": e["f3"], "nrm": e["f3"],
                "idx": e["u"], "val": e["f"],
                "copies": 0, "place": e["f4"], "which": e["u"], "grown": e["f"], "tone": e["f4"]}
        full.update(d)
        for k, v in full.items():
            if k in last and (last[k] is v or isinstance(v, (int, float, tuple)) and isinstance(last[k], (int, float, tuple)) and last[k] == v):
                continue  # as the last draw left it
            last[k] = v
            if k == "model":
                dd[k] = spy.float4x4(np.asarray(v, np.float32))
            elif k in ("base", "tint", "foam", "extra", "centre"):
                dd[k] = spy.float4(*_f4(v, 1.0 if k in ("base", "tint") else 0.0))
            elif k in ("first", "lighting_override"):
                dd[k] = int(v)
            elif k in ("indexed", "stripes", "flags", "copies"):
                dd[k] = int(v)
            elif k in ("alpha", "fine"):
                dd[k] = float(v)
            else:
                dd[k] = v
        for name, vals in (extra_blocks or {}).items():
            blk = cur[name]
            for k, v in vals.items():
                blk[k] = v
        x0, y0, w, h = self._viewport
        self.rp.set_render_state({"viewports": [spy.Viewport({"x": float(x0), "y": float(y0), "width": float(w),
                                                              "height": float(h), "min_depth": 0.0,
                                                              "max_depth": 1.0})],
                                  "scissor_rects": [spy.ScissorRect(dict(zip(("min_x", "min_y", "max_x", "max_y"),
                                                                             self.clip or (x0, y0, x0 + w, y0 + h), strict=True)))]})
        if parts is None:
            self.rp.draw({"vertex_count": int(count)})
            self.draws += 1
            return
        for v0, n, i0, k in parts:
            self.rp.draw({"vertex_count": n, "start_vertex_location": v0, "instance_count": k, "start_instance_location": i0})
        self.draws += len(parts)

    def backdrop(self, top, bottom) -> None:
        self._draw("bg", State(depth_test=False, depth_write=False), 3, {"tint": top, "foam": bottom})

    def fullscreen(self, prog: str, state: State, blocks: dict | None = None, d: dict | None = None) -> None:
        self._draw(prog, state, 3, d or {}, blocks)

    def picture(self, name: str, image: np.ndarray, corners, opacity: float, depth: str) -> None:
        """A reference picture ((h, w, 4) uint8, kept under ``name`` while it is the same array) between four corners in the world. ``depth``: default
        (hidden by what is in front), front (over everything) or back (behind everything)."""
        spy = self.spy

        def make():
            a = np.ascontiguousarray(image, np.uint8)
            levels = [a]
            while max(levels[-1].shape[:2]) > 1:  # smaller copies: a big picture seen small does not shimmer
                b = levels[-1]
                h, w = max(1, b.shape[0] // 2), max(1, b.shape[1] // 2)
                q = b[: 2 * h, : 2 * w] if min(b.shape[:2]) > 1 else np.broadcast_to(b[: max(1, 2 * h), : max(1, 2 * w)], b[: 2 * h, : 2 * w].shape)
                r = q.reshape(h, q.shape[0] // h, w, q.shape[1] // w, 4).astype(np.uint16)
                levels.append(np.ascontiguousarray((r.sum((1, 3)) // (r.shape[1] * r.shape[3])).astype(np.uint8)))
            t = self.dev.create_texture(format=spy.Format.rgba8_unorm, width=a.shape[1], height=a.shape[0], mip_count=len(levels),
                                        usage=spy.TextureUsage.shader_resource | spy.TextureUsage.copy_destination)
            for i, b in enumerate(levels):
                t.copy_from_numpy(b, 0, i)
            return (t,)

        tex = self.kept(f"picture_{name}", (image,), make)[0]
        if self._smooth is None:
            linear, edge = spy.TextureFilteringMode.linear, spy.TextureAddressingMode.clamp_to_edge
            self._smooth = self.dev.create_sampler(min_filter=linear, mag_filter=linear, mip_filter=linear, max_anisotropy=8,
                                                   address_u=edge, address_v=edge, address_w=edge)
        solid = opacity >= 0.999 and depth == "default"
        state = ON_TOP if depth == "front" else State(blend=True, depth_write=solid, normals=False, bias=0.0 if depth == "back" else 1.0)
        self._draw("picture", state, 6, {}, {"PictureIn": {
            "image": tex, "lin": self._smooth, "corner": [spy.float4(*_f4(c, 1.0)) for c in np.asarray(corners, float)],
            "how": spy.float4(float(opacity), float(depth == "back"), 0.0, 0.0)}})

    def grid(self, centre, extent: float, minor, major, fade: float, side: int | None = None, behind=(0, 0, 0), step: float = 0.1) -> None:
        """The floor's grid round ``centre``, or for ``side`` 0 (X) and 1 (Y) one that faces the view, ``behind`` it all."""
        up = side in (0, 1)
        self._draw("grid", OVERLAY, 6, {"centre": np.add(centre, behind) if up else centre, "extra": (extent, fade, side + 1 if up else 0, step),
                                        "tint": minor, "foam": major})

    def mesh(self, pos, nrm, idx=None, *, model=None, base=(1, 1, 1), veil: float = 0.0, inside=None,
             first: int = 0, count: int | None = None, state: State = OPAQUE, flat: bool = False,
             keep: tuple | None = None, prog: str = "mesh", extra=(0.0, -1.0, 0.0, 0.0),
             heat: tuple | None = None, rgb=None, tint=(0.0, 0.0, 0.0, 0.0), fine: bool = False, blocks: dict | None = None) -> None:
        """Triangles (``idx`` rows, or every three of ``pos``) lit as Solid (or flat), ``veil`` see-through.
        ``keep`` = (name, owner): the vertex buffers stay while ``owner``'s arrays are the same objects.
        ``first`` / ``count``: a range of the index (or vertex) list. ``heat`` = (min, max): ``inside`` is then a
        value per vertex drawn on Heatmap's ramp over that range (no rings). ``rgb``: a colour per vertex (V, 3)
        uint8 sRGB instead of ``base``, with ``tint`` (r, g, b, share) laid over it. ``fine``: leaves and the like,
        which Solid gives no cavity and no outline."""
        if rgb is not None and heat is None:
            q = np.asarray(rgb, np.uint32)
            inside = (q[:, 0] | q[:, 1] << 8 | q[:, 2] << 16).astype(np.float32)
        if heat is not None:
            keep, extra = None, (0.0, -1.0, float(heat[0]), float(heat[1]))
        if self.note is not None:
            place = None if model is None else np.asarray(model, float).tobytes()
            if keep is not None:
                self._noted(keep[1], keep[0], first, count, place)
            else:
                self._noted((), print_of(pos), print_of(idx), first, count, place)
            return
        if self._outside(keep, pos, idx, first, count, model):
            return
        if keep is not None:
            def make():
                bufs = [self.static_buffer(pos, cols=3), self.static_buffer(nrm, cols=3)]
                bufs.append(self.static_buffer(np.asarray(idx).ravel(), np.uint32) if idx is not None else None)
                bufs.append(self.static_buffer(inside) if inside is not None else None)
                return tuple(bufs)

            bp, bn, bi, bv = self.kept(keep[0], keep[1], make)
        else:
            bp, bn = self.buffer(pos, cols=3), self.buffer(nrm, cols=3)
            bi = self.buffer(np.asarray(idx).ravel(), np.uint32) if idx is not None else None
            bv = self.buffer(inside) if inside is not None else None
        n = (np.asarray(idx).size if idx is not None else len(pos)) if count is None else count
        self.triangles += int(n) // 3
        d = {"model": np.eye(4) if model is None else model, "base": (*base[:3], 1.0 - veil), "first": first,
             "indexed": int(bi is not None),
             "stripes": (2 if heat is not None else 3 if rgb is not None else 1) if bv is not None else 0, "lighting_override": int(flat),
             "pos": bp, "nrm": bn, "extra": extra, "fine": float(fine)}
        if rgb is not None:
            d["tint"] = tint
        if bi is not None:
            d["idx"] = bi
        if bv is not None:
            d["val"] = bv
        self._draw(prog, state, int(n), d, blocks)

    def copies(self, c, picked, *, base=(1, 1, 1), own: bool = True, veil: float = 0.0, state: State = OPAQUE, flat: bool = False,
               name: str = "copies", chosen: str = "", prog: str = "mesh", extra=(0.0, -1.0, 0.0, 0.0)) -> None:
        """The copies ``picked`` of ``c`` (core/copies_draw), in colours of their ``own`` or all in ``base``. ``name``: what ``c`` is
        kept under on the card, ``chosen``: what this choice of its copies is (that name's own if not given)."""
        if self._noted((c,), "copies"):  # (which copies are drawn follows the camera: no new shadows for that)
            return
        if self.pick is not None:
            picked = self.pick(c)
        if not picked.draws:
            return
        self.triangles += sum(n * k for _, n, _, k in picked.draws)
        P, N, I, C, M = self.kept(name, (c,), lambda: (
            self.static_buffer(c.P, cols=3), self.static_buffer(c.N, cols=3), self.static_buffer(c.T.ravel(), np.uint32),
            self.static_buffer(c.rgb), self.static_buffer(c.M, cols=4)))
        toned = {} if c.tone is None else {"tone": self.kept(name + "_tone", (c,), lambda: (self.static_buffer(c.tone, cols=4),))[0]}
        if self.pick is not None:
            which, grown = self.buffer(picked.rows, np.uint32), self.buffer(picked.grown)
        else:
            which, grown = self.kept(chosen or name + "_picked", (picked,), lambda: (
                self.static_buffer(picked.rows, np.uint32), self.static_buffer(picked.grown)))
        self._draw(prog, state, 1, {
            "base": (*base[:3], 1.0 - veil), "tint": (*base[:3], 0.0 if own else 1.0), "indexed": 1, "stripes": 3, "lighting_override": int(flat),
            "extra": extra, "fine": 1.0, "pos": P, "nrm": N, "idx": I, "val": C, "copies": 2 if toned else 1, "place": M, "which": which, "grown": grown, **toned},
            parts=[(3 * t, 3 * n, a, k) for t, n, a, k in picked.draws])

    def lines(self, pts, rgba, width: float = 1.0, depth: bool = True, keep: tuple | None = None) -> None:
        """Segments (pairs of points) ``width`` device pixels wide, blended; ``depth`` False draws on top."""
        pts = np.asarray(pts)
        n = len(pts) - len(pts) % 2
        if n < 2:
            return
        if keep is not None:
            (b,) = self.kept(keep[0], keep[1], lambda: (self.static_buffer(pts[:n], cols=3),))
        else:
            b = self.buffer(pts[:n], cols=3)
        st = OVERLAY if depth else ON_TOP
        self._draw("line", st, 3 * n, {"pos": b, "tint": rgba, "extra": (float(width), 0, 0, 0)})

    def line_sets(self, sets) -> None:
        """``lines`` for many small sets [(points, rgba, width)] on top of everything, in their order, sent to the card as one."""
        sets = [(np.asarray(p, np.float32)[: len(p) - len(p) % 2], c, w) for p, c, w in sets if len(p) > 1]
        if not sets:
            return
        b, first = self.buffer(np.concatenate([p for p, _, _ in sets]), cols=3), 0
        for pts, rgba, width in sets:
            self._draw("line", ON_TOP, 3 * len(pts), {"pos": b, "first": first, "tint": rgba, "extra": (float(width), 0, 0, 0)})
            first += len(pts)

    def spheres(self, pos, values, radius: float, deep, foam, light_view, mode: int = 0, rng=(0.0, 1.0),
                alpha: float = 1.0, prog: str = "sphere", state: State | None = None, blocks=None) -> None:
        """Round sprites with true depth (particles, smoke, debris). mode 0: deep to foam by value, 1: Heatmap's
        ramp over ``rng``, 2: flat deep."""
        pos = np.asarray(pos)
        if not len(pos) or (self.note is not None and self._noted((), print_of(pos), float(radius))):
            return
        d = {"pos": self.buffer(pos, cols=3), "extra": (float(radius), float(mode), *map(float, rng)),
             "tint": deep, "foam": foam, "centre": light_view, "alpha": alpha}
        if values is not None:
            d["val"], d["indexed"] = self.buffer(values), 1
        st = state or State(blend=alpha < 1.0, depth_write=alpha >= 1.0)
        self._draw(prog, st, 6 * len(pos), d, blocks)

    # -- the field view ------------------------------------------------------------------------------------------
    def _field_textures(self, packed: dict):
        spy = self.spy

        def make():
            idx = np.ascontiguousarray(packed["index"], np.int32)
            at = np.ascontiguousarray(packed["atlas"], np.uint8)
            rg = np.ascontiguousarray(packed["ranges"], np.float32)
            rg4 = np.zeros(rg.shape[:2] + (4,), np.float32)
            rg4[..., :2] = rg
            rc = np.ascontiguousarray(packed["records"], np.float32)
            use = spy.TextureUsage.shader_resource
            t_idx = self.dev.create_texture(type=spy.TextureType.texture_3d, format=spy.Format.r32_sint,
                                            width=idx.shape[2], height=idx.shape[1], depth=idx.shape[0], usage=use,
                                            data=idx)
            t_at = self.dev.create_texture(type=spy.TextureType.texture_3d, format=spy.Format.r8_unorm,
                                           width=at.shape[2], height=at.shape[1], depth=at.shape[0], usage=use,
                                           data=at)
            t_rg = self.dev.create_texture(format=spy.Format.rgba32_float, width=rg4.shape[1], height=rg4.shape[0],
                                           usage=use, data=rg4)
            t_rc = self.dev.create_texture(format=spy.Format.rgba32_float, width=rc.shape[1], height=rc.shape[0],
                                           usage=use, data=rc)
            rs = packed.get("rest")
            rs = np.zeros((1, 1, 1, 4), np.float32) if rs is None else np.ascontiguousarray(rs, np.float32)
            t_rs = self.dev.create_texture(type=spy.TextureType.texture_3d, format=spy.Format.rgba32_float,
                                           width=rs.shape[2], height=rs.shape[1], depth=rs.shape[0], usage=use, data=rs)
            return (t_idx, t_at, t_rg, t_rc, t_rs)

        return self.kept("field:%x" % id(packed), (packed,), make)

    def hold(self, lives) -> None:
        """Keep the bricks of fields that this frame leaves out (``unseen``) on the card, and take a few new ones there: a turn
        of the camera must not wait for all of them at once."""
        new = 0
        for lv in lives:
            there = "field:%x" % id(lv.packed) in self._kept
            if there or new < HOLD_NEW:
                new += not there
                self._field_textures(lv.packed)

    def _paint_buffers(self, pack) -> tuple:
        """The buffers of a paint_view.Pack. After a brush stroke only the texels it changed go up."""
        name = "paint:%x" % id(pack.keys)  # (a stroke's pack shares its bricks with the one before)
        got = self._kept.get(name)
        old = got[0][0] if got is not None else None
        if old is not None and old is not pack:
            if old.keys is pack.keys and (all(pack.texels[c] is old.texels[c] for c in pack.texels)
                                          or (pack.before is not None and pack.before() is old)):
                assert got is not None
                keys, bricks, *tex = got[1]
                enc = None
                for buf, c in zip(tex, pack.texels, strict=True):
                    for start, n in pack.runs.get(c, ()) if pack.texels[c] is not old.texels[c] else ():
                        enc = enc or self.dev.create_command_encoder()
                        enc.upload_buffer_data(buf, 4 * start, np.ascontiguousarray(pack.texels[c][start:start + n]))
                if enc is not None:
                    self.dev.submit_command_buffer(enc.finish())
                self._kept[name] = ((pack,), got[1])
            else:
                self.drop(name)

        def make():
            return (self.static_buffer(pack.keys, np.uint32), self.static_buffer(pack.bricks, np.uint32, cols=2),
                    *(self.static_buffer(pack.texels[c], np.uint32) for c in pack.texels))

        return self.kept(name, (pack,), make)

    def field(self, live, *, base, pixel: float, mode: int = 0, line=(1.0, 1.0, 1.0), alpha: float = 1.0,
              edge_alpha: float = 0.35, grid_step: float = 1.0, state: State = OPAQUE, ortho_dir=None,
              look=None, paint: bool = True, places=None, own=None) -> None:
        """Trace ``live`` (field_store.LiveField) over its box: mode 0 Solid, 1 Wire, 2 X-ray, 3 Lit (HDR, the film
        block's light), 4 depth only (``ortho_dir``: parallel rays, the shadow map). ``look`` (Lit): (roughness,
        mottle scale m, mottle amount, second colour[, snow (F0, micro depth m, glints per m^2, micro scale m),
        wrap rgb]) of the surface's own material; None: the film's roughness. Textures read through the store's rest
        offsets (MPM) where it has them. ``own`` (Lit): (roughness, metalness) of the object's material. ``places``: the (4, 4) turns and moves it stands at, all of them one draw. The field's paint shows in Solid and Lit (a picture's own textures in Lit only)."""
        places = [np.eye(4)] if places is None else places
        if self._noted((live.packed,), np.asarray(places, np.float32).tobytes()):
            return
        self.triangles += FIELD_COST * len(places)
        spy = self.spy
        pack = getattr(live, "paint", None)
        if mode not in (0, 3) or look or not paint or (pack is not None and mode == 0 and not pack.painted):
            pack = None
        if pack is not None:
            pb = self._paint_buffers(pack)
            p_rows, p_ints = self.buffer(pack.rows, cols=4), self.buffer(pack.ints, np.int32, cols=4)
        else:
            if self._no_paint is None:
                u = self.static_buffer(np.zeros(1), np.uint32)
                self._no_paint = (u, self.static_buffer(np.zeros(2), np.uint32, cols=2), u, u, u, self.static_buffer(np.zeros(4), cols=4),
                                  self.static_buffer(np.zeros(4), np.int32, cols=4))
            *pb, p_rows, p_ints = self._no_paint
        pk = live.packed
        t_idx, t_at, t_rg, t_rc, t_rs = self._field_textures(pk)
        lev_lo = [spy.int4(0, 0, 0, 0)] * 8
        lev_dim = [spy.int4(0, 0, 0, 0)] * 8
        for i in range(pk["levels"]):
            lev_lo[i] = spy.int4(*pk["lo"][i], int(pk["zoff"][i]))
            lev_dim[i] = spy.int4(*pk["dims"][i], 0)
        v = {"lev_lo": lev_lo, "lev_dim": lev_dim, "slots": spy.int4(*pk["slots"], int(pk["levels"])),
             "origin": spy.float4(*pk["origin"], float(pk["cell"])), "lo": spy.float4(*live.lo, float(pk["band"])),
             "hi": spy.float4(*live.hi, float(pk["lip"])), "line_col": spy.float4(*line[:3], float(edge_alpha)),
             "pixel": float(pixel), "mode": int(mode), "has_edges": int(bool(pk["edges"])), "alpha": float(alpha),
             "grid_step": float(grid_step), "ortho": int(ortho_dir is not None), "own": spy.float2(*(own or (-1.0, 0.0))),
             "ortho_dir": spy.float4(*_f4(ortho_dir if ortho_dir is not None else (0, 0, 1))),
             "look": spy.float4(*((float(look[0]), float(look[1]), float(look[2]), 0.0) if look else (-1.0, 0, 0, 0))),
             "look2": spy.float4(*((*map(float, look[3][:3]), 0.0) if look else (0.0, 0.0, 0.0, 0.0))),
             "look3": spy.float4(*(tuple(float(c) for c in look[4][:4]) if look and len(look) > 4 else (0, 0, 0, 0))),
             "look4": spy.float4(*(tuple(float(c) for c in look[5][:3]) if look and len(look) > 5 else (0, 0, 0)),
                                 1.0 if pk.get("rest") is not None else 0.0),
             "places": self.buffer(np.asarray(places)[:, :3], cols=4),
             "index": t_idx, "rest": t_rs,
             "atlas": t_at,
             "ranges": t_rg, "recs": t_rc, "p_n": pack.parts if pack is not None else 0, "p_pad": spy.int3(0, 0, 0),
             "p_rows": p_rows, "p_ints": p_ints, "p_keys": pb[0], "p_bricks": pb[1], "p_col": pb[2], "p_rm": pb[3], "p_emi": pb[4]}
        st = State(blend=state.blend or mode != 4, depth_test=state.depth_test,
                   depth_write=state.depth_write, cull="front",
                   normals=state.normals, bias=state.bias)
        self._draw("field", st, 36, {"base": (*base[:3], 1.0)}, {"V": v}, parts=[(0, 36, 0, len(places))])


def print_of(a) -> tuple | None:
    """A fingerprint of an array's values, for the ones made anew each frame."""
    if a is None:
        return None
    a = np.ascontiguousarray(a)
    return a.shape, zlib.crc32(a.view(np.uint8).reshape(-1) if a.size else b"")


def film_block_defaults(spy, shadow_map, shadow_cmp, wet_map, lamps: dict) -> dict:
    """Every field of film.slang's Film block, neutral: no shadow, a grey studio sky."""
    eye4 = spy.float4x4(np.eye(4, dtype=np.float32))
    g = (0.5, 0.5, 0.5, 0.0)
    return {"light_vp": eye4, "inv_view_proj": eye4, "inv_view": eye4, "inv_proj": eye4,
            "zenith": spy.float4(*g), "horizon": spy.float4(*g), "ground": spy.float4(*g),
            "key_dir": spy.float4(0.35, -0.5, 0.8, 0.0), "key_col": spy.float4(3.0, 3.0, 3.0, 0.0),
            "ground_centre": spy.float4(0, 0, 0, 1), "ground_albedo": spy.float4(0.5, 0.5, 0.5, 0.0),
            "proj_xy": spy.float4(1, 1, 0, 0), "shadow_texel": 0.0, "shadow_offset": 0.0, "rough": 0.5,
            "metallic": 0.0, "linear_base": 0.0, "exposure": 1.0, "fade": 10.0, "ss": 1, "fxaa": 0, "has_shadow": 0,
            "studio": 1.0, "pad": 0.0, "shadow_map": shadow_map, "shadow_cmp": shadow_cmp,
            "wet_lo": spy.float4(0, 0, 1, 1), "wet_n": spy.int4(1, 1, 0, 0), "wet_out": 0.0, "haze": 0.0, "ripple": spy.float2(0, 0),
            "sun_ground": 1.0, "snow_out": 0.0, "snow_col": spy.float4(*g), "wet_map": wet_map,
            "haze_col": spy.float4(0, 0, 0, 0), **lamps}


def make_targets(device, width: int, height: int, color_format: str = COLOR_FORMAT):
    """(colour, normal, depth) textures for a frame of ``width`` x ``height``."""
    import slangpy as spy

    U = spy.TextureUsage
    col = device.create_texture(format=getattr(spy.Format, color_format), width=width, height=height,
                                usage=U.render_target | U.shader_resource | U.unordered_access | U.copy_source
                                | U.copy_destination)
    nrm = device.create_texture(format=getattr(spy.Format, NORMAL_FORMAT), width=width, height=height,
                                usage=U.render_target | U.shader_resource)
    dep = device.create_texture(format=getattr(spy.Format, DEPTH_FORMAT), width=width, height=height,
                                usage=U.depth_stencil | U.shader_resource)
    return col, nrm, dep
