# SPDX-License-Identifier: GPL-3.0-or-later
"""FR4 on Slang: the real-time viewport frame. ``RealtimeFrame(renderer)`` turns a ``SlangRenderer`` into the
viewport's frame: per frame it records

1. ``cache_update`` (rt_update.slang): the light cache glued to level-0 brick facings learns a little more light,
2. ``pt_main`` at 1 sample a pixel with the cache on (pt.slang + rt.slang): the camera's first hit is shaded with
   the cache's shadowed/unshadowed ratio and cached indirect light, later diffuse hits end on the cache, and the
   G-buffer (point, normal, albedo, instance) is written,
3. the denoiser (post.slang: temporal reprojection with motion vectors for moving instances, hot-spot clamp,
   a-trous), and the AgX display transform into an RGBA8 image the viewport presents.

All of it into one command encoder: nothing comes back to the CPU unless a picture is asked for (``image``).
A port of the retired Warp renderer's cache.FieldCache (layout), render.cache_update_kernel (field sites),
denoise.Denoiser and display.py; numbers match its frozen pictures within noise (tests/test_slang_realtime.py,
lavapipe).
"""

from __future__ import annotations

import math
import time

import numpy as np
import slangpy as spy

from .renderer import BUF, DISPATCH_W, device_kernels, drain, shared_kernel, upload_steps

# the Warp renderer's FR4 defaults (cache.py, render.py, denoise.py): one source of truth for both
FIELD_CELLS = 1 << 18
FIELD_RES = (8, 4, 2, 1)
FIELD_GAP = 2.0
# most cache entries one frame works on: a scene of ten thousand stones has ten million, and a dispatch over all of them runs
# into Windows' 2 s limit, which takes the graphics card away. The frames then take turns.
MOST_SITES = 1 << 20
ALPHA_MIN = 0.03
YOUNG_CNT = 8
CACHE_RAYS = 4
STILL_DENOISED, STILL_RAW = 32, 224  # still camera: all denoised up to this many full paths, none from the second on
STILL_CACHE_WEIGHT = 2  # still camera: the cached image counts as this many full paths per pixel
INF = np.float32(3.0e38)
RESV_SIZE = 48  # rt.slang Resv: a ReSTIR DI reservoir


def _buf(dev, a, struct=None):
    a = np.ascontiguousarray(a)
    return dev.create_buffer(usage=BUF, data=a.reshape(-1).view(np.uint8))


def _zeros(dev, n, size):
    """A buffer of n elements of ``size`` bytes, zeroed (a new buffer holds whatever the memory held before)."""
    n = max(int(n), 1)
    return dev.create_buffer(usage=BUF, element_count=n, struct_size=size, data=np.zeros(n * size, np.uint8))


def _fill_rt(cur, bufs: dict, flags: dict) -> None:
    for k, v in bufs.items():
        cur[k] = v
    for k, v in flags.items():
        cur[k] = v


def rt_off(dev, prog):
    """The RT block with the cache and G-buffer off, and its buffers: what still renders bind (tiny, never read)."""
    obj = dev.create_shader_object(spy.ReflectionCursor(prog)["RT"])
    z4 = _zeros(dev, 1, 16)
    zi = _buf(dev, np.array([-1, -1], np.int32))
    bufs = {k: z4 for k in ("e", "ei", "f_cen", "f_s_p", "f_s_n", "f_o2w", "gb_pos", "gb_nrm", "gb_alb", "gb_mat", "gb_ng")}
    rs = _zeros(dev, 1, RESV_SIZE)
    bufs.update(rs_cur=rs, rs_fin=rs)
    bufs.update({k: zi for k in ("f_ibase", "f_soff", "f_slot", "f_brick", "f_s_off", "gb_ins")})
    bufs.update(sus=_zeros(dev, 1, 8), f_split=_buf(dev, np.zeros(2, np.float32)), u_site=_zeros(dev, 1, 8))
    _fill_rt(spy.ShaderCursor(obj), bufs, {"on": 0, "res": 0, "smooth": 1, "gb_on": 0, "n_sites": 0, "lod_spread": 0.0,
                                     "restir": 0})
    return obj, bufs  # keep the buffers with the block


def _sheets(depth: np.ndarray, key: np.ndarray, n: int) -> np.ndarray:
    """cache._sheets: per brick facing, the depth between two sheets (middle of the widest gap > FIELD_GAP)."""
    split = np.full(n, np.inf, np.float32)
    if not len(key):
        return split
    o = np.lexsort((depth, key))
    k, dd = key[o], depth[o]
    same = k[1:] == k[:-1]
    gap = np.where(same, dd[1:] - dd[:-1], -1.0)
    best = np.full(n, -1.0)
    np.maximum.at(best, k[1:], gap)
    hit = same & (gap == best[k[1:]]) & (gap > FIELD_GAP)
    split[k[1:][hit]] = 0.5 * (dd[1:][hit] + dd[:-1][hit])
    return split


def ocio_display_program(dev, view: str, display: str = "sRGB"):
    """(program, tables) of the display pass with OCIO's shader for ``view`` on ``display``, or None where
    post.slang's own display pass draws it (AgX and Standard on sRGB)."""
    from .. import ocio

    v = ocio.view_name(view)
    if v in ("AgX", "Standard") and display == "sRGB":
        return None
    src, tables = ocio.gpu_shader(v, display)
    name = "".join(c if c.isalnum() else "_" for c in f"post_ocio_{v}_{display}")
    mod = dev.load_module_from_source(name, src + '\n#define OCIO_VIEW 1\n#include "post.slang"\n')
    return dev.link_program([mod], [mod.entry_point("display")]), tables


SAMPLE_ROWS = 8192  # bricks sampled at once (150 MB of GPU memory, given back after)


def surface_samples(r, row0: int, nrows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GPU: one surface sample per level-0 cell the surface crosses, in a store's bricks (rows, points, normals), in the cells'
    order. A share of the bricks at a time, and only the samples come back: room for every cell of a person's bricks was
    gigabytes, and the window stood still for half a minute while they were filled and read."""
    return drain(sample_steps(r, row0, nrows))


def sample_steps(r, row0: int, nrows: int):
    """``surface_samples`` in steps, a share of the bricks each."""
    dev = r.dev
    none = np.zeros((0, 3))
    if nrows <= 0:
        return np.zeros(0, np.int64), none, none
    if not hasattr(r, "_samp_kernel"):
        _, r._samp_kernel = r.shared_kernel("rt.slang", ["cache_samples"])
    most = min(nrows, SAMPLE_ROWS) * 512
    sp, sn, cell = (dev.create_buffer(usage=BUF, element_count=most, struct_size=k) for k in (16, 16, 4))
    rows, points, normals = [], [], []
    for start in range(0, nrows, SAMPLE_ROWS):
        yield
        n = min(nrows - start, SAMPLE_ROWS) * 512
        found = _zeros(dev, 1, 4)
        enc = dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            so = pe.bind_pipeline(r._samp_kernel.pipeline)
            cur = spy.ShaderCursor(so)
            cur["R"] = r.res
            cur["g_samp"]["row0"] = int(row0 + start)
            cur["g_samp"]["n"] = int(n)
            cur["g_samp"]["sp"] = sp
            cur["g_samp"]["sn"] = sn
            cur["g_samp"]["cell"] = cell
            cur["g_samp"]["found"] = found
            cur["g_samp"]["dispatch_w"] = DISPATCH_W
            pe.dispatch([DISPATCH_W, (n + DISPATCH_W - 1) // DISPATCH_W, 1])
        dev.submit_command_buffer(enc.finish())
        k = int(found.to_numpy().view(np.uint32)[0])
        if not k:
            continue
        got = []
        enc = dev.create_command_encoder()
        for b, size in ((cell, 4), (sp, 16), (sn, 16)):
            got.append(dev.create_buffer(usage=BUF, element_count=k, struct_size=size))
            enc.copy_buffer(got[-1], 0, b, 0, k * size)
        dev.submit_command_buffer(enc.finish())
        at = got[0].to_numpy().view(np.uint32)[:k].astype(np.int64)
        o = np.argsort(at)
        rows.append(row0 + start + at[o] // 512)
        for out, b in ((points, got[1]), (normals, got[2])):
            out.append(b.to_numpy().view(np.float32).reshape(-1, 4)[:k, :3][o].astype(np.float64))
    if not rows:
        return np.zeros(0, np.int64), none, none
    return np.concatenate(rows), np.concatenate(points), np.concatenate(normals)


class CacheLayout:
    """FieldCache's layout on the Slang side: per store, the surface samples grouped into brick-facing entries."""

    @classmethod
    def steps(cls, r, cells: int = FIELD_CELLS, res: int | None = None):
        """The layout made in steps (``renderer.drain``): the GPU samples the surface a share at a time, the rest needs none."""
        rows0, nrows = cls._rows(r)
        t0, samp = time.perf_counter(), []
        for a, n in zip(rows0, nrows, strict=True):
            samp.append((yield from sample_steps(r, a, n)))
        sample_s = time.perf_counter() - t0
        yield
        lay = cls(r, cells, res, samp)
        lay.sample_s = sample_s
        return lay

    @staticmethod
    def _rows(r) -> tuple[list[int], list[int]]:
        """Each store's first brick row and how many it has."""
        rows0 = [int(x) for x in r.np_store["base"]]
        return rows0, [b - a for a, b in zip(rows0, [*rows0[1:], int(r.n_bricks)], strict=True)]

    def __init__(self, r, cells: int = FIELD_CELLS, res: int | None = None, samp: list | None = None):
        """``samp``: every store's ``surface_samples``, taken already."""
        inst_store = r.np_inst["store"].astype(np.int64) if len(r.np_inst) else np.zeros(0, np.int64)
        n_rows = int(r.n_bricks)
        rows0, nrows = self._rows(r)
        nst = len(rows0)
        t0 = time.perf_counter()
        if samp is None:
            samp = [surface_samples(r, rows0[s], nrows[s]) for s in range(nst)]
        self.sample_s = time.perf_counter() - t0
        uses = np.bincount(inst_store, minlength=nst)
        lay, n_face = [], 0
        for s, (row, p, nrm) in enumerate(samp):
            a0 = np.argmax(np.abs(nrm), axis=1) if len(nrm) else np.zeros(0, np.int64)
            f = 2 * a0 + (nrm[np.arange(len(nrm)), a0] < 0)
            depth = p[np.arange(len(p)), a0]
            key = 6 * row + f
            split = _sheets(depth, key, 6 * n_rows)
            layer = (depth > split[key]).astype(np.int64)
            used = np.zeros(6 * n_rows, np.int64)
            np.maximum.at(used, key, layer + 1)
            lay.append((f, key, layer, split, used))
            n_face += int(used.sum()) * int(uses[s])
        if res is None:
            res = next((q for q in FIELD_RES if n_face * q * q <= cells), FIELD_RES[-1])
        self.res = int(res) if n_face else 0
        rr = max(self.res, 1) ** 2
        rq = max(self.res, 1)
        slot = np.full(6 * max(n_rows, 1), -1, np.int64)
        split_all = np.full(6 * max(n_rows, 1), np.inf, np.float32)
        cen_all, brick_all, sp_all, sn_all, cnt_all, store_first, store_n = [], [], [], [], [], [], []
        total = 0
        for s, ((row, p, nrm), (f, key, layer, split, used)) in enumerate(zip(samp, lay)):
            keys = np.arange(6 * rows0[s], 6 * (rows0[s] + nrows[s]))
            u = used[keys]
            first = np.concatenate([[0], np.cumsum(u * rr)[:-1]]) if len(u) else np.zeros(0, np.int64)
            slot[keys] = np.where(u > 0, first, -1)
            split_all[keys] = split[keys]
            n_ent = int(u.sum()) * rr
            ax = f // 2
            uv = np.where((ax == 0)[:, None], p[:, [1, 2]], np.where((ax == 1)[:, None], p[:, [0, 2]], p[:, [0, 1]]))
            iuv = np.clip(np.floor(uv * (rq / 8.0)).astype(np.int64), 0, rq - 1)
            ent = slot[key] + layer * rr + iuv[:, 1] * rq + iuv[:, 0]
            o = np.argsort(ent, kind="stable")
            cnt = np.bincount(ent, minlength=n_ent)
            cen = np.stack([np.bincount(ent, weights=p[:, k], minlength=n_ent) for k in range(3)], 1) if n_ent else np.zeros((0, 3))
            cen /= np.maximum(cnt, 1)[:, None]
            cen[cnt == 0] = 1.0e30
            brick = np.zeros(n_ent, np.int64)
            brick[ent] = row
            cen_all.append(cen)
            brick_all.append(brick)
            cnt_all.append(cnt)
            sp_all.append(p[o])
            sn_all.append(nrm[o])
            store_first.append(total)
            store_n.append(n_ent)
            total += n_ent
        cnt_cat = np.concatenate(cnt_all) if cnt_all else np.zeros(0, np.int64)
        s_off = np.concatenate([[0], np.cumsum(cnt_cat)]).astype(np.int32)
        ibase, soff, sites = [], [], []
        acc = 0
        for i, s in enumerate(inst_store):
            ibase.append(acc)
            soff.append(store_first[s])
            e = np.nonzero(cnt_all[s] > 0)[0]
            sites.append(np.stack([np.full(len(e), i), e], 1))
            acc += store_n[s]
        self.n_entries = int(acc)
        self.sites = np.concatenate(sites).astype(np.int32) if sites else np.zeros((0, 2), np.int32)
        self.n_samples = int(s_off[-1])

        def f4(a):
            out = np.zeros((max(len(a), 1), 4), np.float32)
            out[:len(a), :3] = a
            return out

        self.arrays = {
            "f_ibase": np.array(ibase or [0], np.int32), "f_soff": np.array(soff or [0], np.int32),
            "f_slot": slot.astype(np.int32), "f_split": np.minimum(split_all, INF).astype(np.float32),
            "f_cen": f4(np.concatenate(cen_all) if cen_all else np.zeros((0, 3))),
            "f_brick": (np.concatenate(brick_all) if brick_all and total else np.zeros(1)).astype(np.int32),
            "f_s_off": s_off,
            "f_s_p": f4(np.concatenate(sp_all) if self.n_samples else np.zeros((0, 3))),
            "f_s_n": f4(np.concatenate(sn_all) if self.n_samples else np.zeros((0, 3))),
            "u_site": self.sites if len(self.sites) else np.zeros((1, 2), np.int32),
        }


def _cam(camera) -> dict:
    pos, right, up, fwd = (np.asarray(v, np.float64) for v in camera.basis())
    th = math.tan(math.radians(camera.fov_deg) / 2)
    return {"pos": spy.float4(*pos, th), "right": spy.float4(*right, 0.0), "up": spy.float4(*up, 0.0),
            "fwd": spy.float4(*fwd, 0.0)}


class RealtimeFrame:
    """The viewport's frame on a SlangRenderer: cache update + 1-spp cached path trace + denoise + AgX.

    ``frame()`` records and submits one frame (or ``encode(enc)`` into a caller's encoder, e.g. before a present);
    ``image()`` reads back the displayed RGBA8, ``linear()`` the denoised radiance. ``move_instance`` moves a field
    instance (TLAS refit, cache entries travel with it, the denoiser reprojects its pixels)."""

    def __init__(self, renderer, cache_rays: int = CACHE_RAYS, cells: int = FIELD_CELLS, res: int | None = None,
                 smooth: bool = True, view_weighted: bool = True, max_history: int = 8, passes: int | None = None,
                 sigma_n: float = 64.0, sigma_p: float = 0.004, sigma_l: float = 0.5, plane_tol: float = 0.01,
                 hot: float = 2.0, hot_passes: int = 4, view: str = "agx", exposure: float = 0.0, display: str = "sRGB",
                 restir: bool = True, start: bool = True):
        """``start``: False waits for ``start_steps``, which makes the frame ready in steps (``renderer.drain``)."""
        self._todo = self._steps(renderer, cache_rays, cells, res, smooth, view_weighted, max_history, passes, sigma_n, sigma_p, sigma_l,
                                 plane_tol, hot, hot_passes, view, exposure, display, restir)
        if start:
            drain(self.start_steps())

    def start_steps(self):
        todo, self._todo = self._todo, None
        return todo

    def _steps(self, renderer, cache_rays, cells, res, smooth, view_weighted, max_history, passes, sigma_n, sigma_p, sigma_l,
               plane_tol, hot, hot_passes, view, exposure, display, restir):
        r = self.r = renderer
        dev = self.dev = r.dev
        w, h = r.width, r.height
        t0 = time.perf_counter()
        self.layout = lay = yield from CacheLayout.steps(r, cells, res)
        self.cache_rays = int(cache_rays)
        self.view_weighted = int(view_weighted)
        bufs = {}
        for k, v in lay.arrays.items():
            bufs[k] = yield from upload_steps(dev, v)
        yield
        ne = max(lay.n_entries, 1)
        bufs.update(e=_zeros(dev, ne, 16), ei=_zeros(dev, ne, 16), sus=_zeros(dev, ne, 8))
        self._o2w = np.zeros((max(len(r.inst_mats), 1) * 3, 4), np.float32)
        for i, m in enumerate(r.inst_mats):
            self._o2w[3 * i:3 * i + 3] = m
        bufs["f_o2w"] = _buf(dev, self._o2w)
        self.rt_bufs = bufs
        self.rt = dev.create_shader_object(spy.ReflectionCursor(r.prog)["RT"])
        # ReSTIR DI (restir.slang) gives the camera hits their light from emissive triangles and lamps
        self.restir = int(restir and getattr(r, "n_lights", 0) > 0)
        self._rt_flags = {"on": 1, "res": lay.res, "smooth": int(smooth), "gb_on": 1, "n_sites": len(lay.sites),
                          "restir": self.restir}
        self.setup_s = time.perf_counter() - t0
        yield
        # kernels
        t0 = time.perf_counter()
        self.k_update = r.shared_kernel("rt_update.slang", ["cache_update"])[1]
        self.k_spatial = r.shared_kernel("pt.slang", ["restir_spatial"])[1] if self.restir else None
        self.k_post = {e: shared_kernel(dev, "post.slang", [e])[1]
                       for e in ("temporal", "atrous", "clamp_hot", "remod", "display", "blend", "still_demod",
                                 "still_mix")}
        self._k_display_plain = self.k_post["display"]
        self._k_display_ocio: dict = {}
        self.compile_s = time.perf_counter() - t0
        # denoiser state (denoise.Denoiser defaults)
        if passes is None:
            passes = int(np.clip(round(1.5 * math.log2(max(h, 1) / 135.0)) + 2, 1, 7))
        self.dn = {"max_history": float(max_history), "passes": int(passes), "sigma_n": float(sigma_n),
                   "sigma_p": float(sigma_p), "sigma_l": float(sigma_l), "plane_tol": float(plane_tol),
                   "hot": float(hot), "hot_passes": int(hot_passes)}
        self._ident = np.tile(np.eye(4, dtype=np.float32)[:3], (max(len(r.inst_mats), 1), 1))
        self._to_prev = _buf(dev, self._ident)
        self._post_prog = shared_kernel(dev, "post.slang", ["temporal"])[0]  # the block's layout lives in it: keep it
        self.exposure = float(exposure)
        self.set_grade(None)
        self.display = display
        self.set_view(view, display)
        self.frames = 0
        self._next_site = 0  # where the next frame's part of the light cache starts
        self._moved = False
        self.resize(w, h)

    def kernels(self) -> list:
        """Every kernel a frame is made with."""
        return [k for k in (self.r.kernel, self.k_update, self.k_spatial, *self.k_post.values()) if k is not None]

    def resize(self, width: int, height: int) -> None:
        """New frame size (a widget resize): the per-pixel buffers are made again, the cache and scene stay."""
        r, dev = self.r, self.dev
        w, h = max(int(width), 1), max(int(height), 1)
        npix = w * h
        r.width, r.height = w, h
        r.scene.camera.width, r.scene.camera.height = w, h
        r.accum = _zeros(dev, npix, 16)
        r.u_sum = _zeros(dev, npix, 16)  # FR5 still view: full paths, kept apart from the cached samples
        spy.ShaderCursor(r.res)["g_accum"] = r.accum
        if not hasattr(r, "res_u"):  # the scene block once more, accumulating into u_sum
            r.res_u = dev.create_shader_object(spy.ReflectionCursor(r.prog)["R"])
            r._fill(spy.ShaderCursor(r.res_u))  # noqa: SLF001
        spy.ShaderCursor(r.res_u)["g_accum"] = r.u_sum
        r.samples = 0
        for k in ("gb_pos", "gb_nrm", "gb_alb"):
            self.rt_bufs[k] = _zeros(dev, npix, 16)
        self.rt_bufs["gb_ins"] = _zeros(dev, npix, 4)
        n_rs = npix if self.restir else 1
        for k in ("gb_mat", "gb_ng"):
            self.rt_bufs[k] = _zeros(dev, n_rs, 16)
        for k in ("rs_cur", "rs_fin"):
            self.rt_bufs[k] = _zeros(dev, n_rs, RESV_SIZE)
        cam = r.scene.camera
        spread = 2.0 * math.tan(math.radians(cam.fov_deg) / 2) / w if r.flags["g_lod"] else 0.0
        _fill_rt(spy.ShaderCursor(self.rt), self.rt_bufs, dict(self._rt_flags, lod_spread=float(spread)))
        pb = {k: _zeros(dev, npix, 16) for k in ("h_irr", "h_alb", "h_pos", "h_nrm", "o_irr", "o_alb", "dem", "tmp", "out")}
        pb["o_mv"] = _zeros(dev, npix, 8)
        pb["to_prev"] = self._to_prev
        self.post_bufs = pb
        self.post = dev.create_shader_object(spy.ReflectionCursor(self._post_prog)["PR"])
        cur = spy.ShaderCursor(self.post)
        cur["width"], cur["height"] = w, h
        cur["accum"] = r.accum
        cur["u_sum"] = r.u_sum
        for k in ("gb_pos", "gb_nrm", "gb_alb", "gb_ins"):
            cur[k] = self.rt_bufs[k]
        for k, v in pb.items():
            cur[k] = v
        self.img = dev.create_texture(format=spy.Format.rgba8_unorm, width=w, height=h,
                                      usage=spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
                                      | spy.TextureUsage.copy_source)
        self.prev_cam = None
        self.u_samples = 0

    # -- scene changes ---------------------------------------------------------------------------------------------
    def move_instance(self, i: int, matrix) -> None:
        """Move field instance ``i`` to ``matrix`` (3x4 local -> world). Its cache entries move with it; the denoiser
        reprojects its pixels by the motion since the last frame."""
        r = self.r
        m = np.eye(4)
        m[:3, :] = np.asarray(matrix, np.float64).reshape(3, 4)
        old = np.eye(4)
        old[:3, :] = r.inst_mats[i]
        # this frame's world -> last frame's world for points of instance i
        self._ident[3 * i:3 * i + 3] = (old @ np.linalg.inv(m))[:3].astype(np.float32)
        self._moved = True
        r.inst_mats[i] = m[:3, :]
        r.np_inst[i]["w2o"] = np.linalg.inv(m)[:3, :]
        r.bufs["g_inst"].copy_from_numpy(np.ascontiguousarray(r.np_inst).view(np.uint8))
        self._o2w[3 * i:3 * i + 3] = m[:3, :]
        self.rt_bufs["f_o2w"].copy_from_numpy(self._o2w)
        from .renderer import tlas_instance

        for j, (k, lvl, blas, mask) in enumerate(r.il_entries):  # every level of the instance
            if k == i:
                r.il.write(j, tlas_instance(m[:3, :], k, lvl, blas, mask))
        self._tlas_dirty = True

    def _rebuild_tlas(self, enc) -> None:
        r = self.r
        d = spy.AccelerationStructureBuildDesc({"inputs": [r.il.build_input_instances()]})
        d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
        if not hasattr(self, "_tlas_scratch"):
            sizes = self.dev.get_acceleration_structure_sizes(d)
            self._tlas_scratch = self.dev.create_buffer(size=max(sizes.scratch_size, 256),
                                                        usage=spy.BufferUsage.unordered_access)
        enc.build_acceleration_structure(desc=d, dst=r.tlas, src=None, scratch_buffer=self._tlas_scratch)

    def reset(self) -> None:
        """Drop the denoiser's history (a cut)."""
        self.prev_cam = None

    def forget(self, enc) -> None:
        """Start over as a new frame does (the surfaces changed colour): the light cache empties, the denoiser's
        history, ReSTIR's reservoirs and the still view's samples go."""
        for k in ("e", "ei", "sus", "rs_cur", "rs_fin"):
            enc.clear_buffer(self.rt_bufs[k])
        for k in ("h_irr", "h_alb", "h_pos", "h_nrm"):
            enc.clear_buffer(self.post_bufs[k])
        enc.clear_buffer(self.r.accum)
        enc.clear_buffer(self.r.u_sum)
        self.r.samples = self.u_samples = self.frames = 0
        self.reset()

    # -- one frame -------------------------------------------------------------------------------------------------
    def _bind_scene(self, cur, frame: dict) -> None:
        cur["R"] = self.r.res
        cur["RT"] = self.rt
        cur["g_frame"] = frame

    def encode_update(self, enc, frame: dict, seed: int, rays: int) -> None:
        """Record one update of the light cache: every entry, or the next ``MOST_SITES`` of a scene that has more."""
        n = len(self.layout.sites)
        if not n:
            return
        turn = min(n, MOST_SITES)
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(self.k_update.pipeline))
            self._bind_scene(cur, frame)
            cur["g_upd"] = {"rays": int(rays), "seed": int(seed) + 15485863, "alpha_min": ALPHA_MIN, "young_cnt": YOUNG_CNT,
                            "view_w": self.view_weighted, "cam_pos": frame["cam_pos"], "dispatch_w": DISPATCH_W,
                            "first": self._next_site, "count": turn}
            pe.dispatch([DISPATCH_W, (turn + DISPATCH_W - 1) // DISPATCH_W, 1])
        self._next_site = (self._next_site + turn) % n

    def encode(self, enc, seed: int | None = None, update: bool = True, clear: bool = True,
               rays: int | None = None) -> None:
        """Record one cached frame: cache update (``update``), 1-spp cached path trace added to the frame's samples
        (``clear``: start them over, as every moving frame does), denoiser, display."""
        r = self.r
        w, h = r.width, r.height
        seed = self.frames if seed is None else int(seed)
        if getattr(self, "_tlas_dirty", False):
            self._rebuild_tlas(enc)
            self._tlas_dirty = False
        if self._moved:
            self._to_prev.copy_from_numpy(self._ident)
        frame = r._frame(self.frames, 1, seed)  # noqa: SLF001
        if update:
            self.encode_update(enc, frame, int(seed), int(rays or self.cache_rays))
        if clear:
            enc.clear_buffer(r.accum)
            r.samples = 0
        frame = r._frame(r.samples, 1, seed)  # noqa: SLF001
        if self.prev_cam is not None:  # ReSTIR temporal reuse reprojects into the last frame's camera
            frame.update(prev_pos=self.prev_cam["pos"], prev_right=self.prev_cam["right"], prev_up=self.prev_cam["up"],
                         prev_fwd=self.prev_cam["fwd"], has_prev=1)
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(r.kernel.pipeline))
            self._bind_scene(cur, frame)
            pe.dispatch([DISPATCH_W, (w * h + DISPATCH_W - 1) // DISPATCH_W, 1])
        if self.restir:
            with enc.begin_compute_pass() as pe:
                cur = spy.ShaderCursor(pe.bind_pipeline(self.k_spatial.pipeline))
                self._bind_scene(cur, frame)
                pe.dispatch([DISPATCH_W, (w * h + DISPATCH_W - 1) // DISPATCH_W, 1])
        r.samples += 1
        self._encode_post(enc)
        self.prev_cam = _cam(r.scene.camera)
        if self._moved:  # the motion is used once: next frame starts from identity unless moved again
            self._ident[:] = np.tile(np.eye(4, dtype=np.float32)[:3], (len(self._ident) // 3, 1))
            self._moved = False
            self._clear_motion = True
        elif getattr(self, "_clear_motion", False):
            self._to_prev.copy_from_numpy(self._ident)
            self._clear_motion = False
        self.frames += 1

    def _pass(self, enc, entry: str, **args) -> None:
        r = self.r
        base = {"cur": _cam(r.scene.camera), "prev": self.prev_cam or _cam(r.scene.camera),
                "has_prev": int(self.prev_cam is not None), "inv_spp": 1.0 / max(r.samples, 1), "max_history": self.dn["max_history"],
                "plane_tol": self.dn["plane_tol"], "step": 1, "sigma_n": self.dn["sigma_n"],
                "sigma_p": self.dn["sigma_p"], "sigma_l": self.dn["sigma_l"], "hot": self.dn["hot"],
                "gain": float(2.0 ** self.exposure), "agx": int(self.view == "agx"), "src": 0, "dst": 1, "wide": 1,
                "wa": 0.0, "wb": 0.0}
        base.update(args)
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(self.k_post[entry].pipeline))
            cur["PR"] = self.post
            cur["g_pass"] = base
            if entry == "display":
                cur["g_disp"]["img"] = self.img
                cur["g_disp"]["graded"] = int(self._graded)
                cur["g_disp"]["grade"] = self._grade
                for name, buf in self._ocio_bufs.items():
                    cur[name] = buf
            pe.dispatch([r.width, r.height, 1])

    def set_grade(self, table) -> None:
        """Colour settings around the view transform (post.slang ``grade_light``): (3 + n, 4) numbers, or None for none."""
        self._graded = table is not None
        self._grade = _buf(self.dev, np.zeros((5, 4), np.float32) if table is None else np.ascontiguousarray(table, np.float32))

    def set_view(self, view: str, display: str = "sRGB") -> None:
        """Show the frame through another OCIO view / display (``orrunrender.ocio``). AgX and Standard on sRGB run
        post.slang's own code (the same pictures as OCIO's, tests/test_ocio.py); any other compiles the display pass
        again with OCIO's shader for the view (once per view and display)."""
        from .. import ocio

        v = ocio.view_name(view)
        self.view, self.display = {"AgX": "agx", "Standard": "standard"}.get(v, v), display
        self._ocio_bufs = {}
        if v in ("AgX", "Standard") and display == "sRGB":
            self.k_post["display"] = self._k_display_plain
            return
        key = (v, display)
        if key not in self._k_display_ocio:
            made = device_kernels(self.dev)
            if ("ocio", *key) not in made:
                prog, tables = ocio_display_program(self.dev, v, display)
                made["ocio", *key] = (tables, self.dev.create_compute_kernel(prog))
            tables, kernel = made["ocio", *key]
            self._k_display_ocio[key] = (kernel,
                                         {k: _buf(self.dev, t) for k, t in tables.items()})
        self.k_post["display"], self._ocio_bufs = self._k_display_ocio[key]

    def _encode_post(self, enc) -> None:
        OUT = 2
        self._pass(enc, "temporal")
        self._pass(enc, "remod", src=self._denoise(enc))
        self._pass(enc, "display", src=OUT)

    def _denoise(self, enc) -> int:
        """The spatial filters over the light in ``dem``; returns the buffer that holds the result."""
        DEM, TMP, OUT = 0, 1, 2
        dn = self.dn
        src = DEM
        if dn["hot"] > 0.0:  # cut hot spots against a wide, luminance-blind blur first (denoise.Denoiser)
            a, b = DEM, TMP
            for i in range(dn["hot_passes"]):
                self._pass(enc, "atrous", src=a, dst=b, step=1 << i, sigma_l=1.0e9)
                a, b = b, (OUT if i == 0 else a)
            self._pass(enc, "clamp_hot", wide=a, dst=b)
            src = b
        # a-trous ping-pong between the two buffers that aren't src
        free = [x for x in (DEM, TMP, OUT) if x != src]
        for i in range(dn["passes"]):
            dst = free[0] if src != free[0] else free[1]
            self._pass(enc, "atrous", src=src, dst=dst, step=1 << i)
            src = dst
        return src

    def encode_unbiased(self, enc, seed: int) -> None:
        """FR5 still view: one full path a pixel (level 0, no cache) into u_sum, then the still blend + display:
        the cached image counts as STILL_CACHE_WEIGHT full paths, so its bias fades as K / (K + n)."""
        r = self.r
        w, h = r.width, r.height
        if self.u_samples == 0:
            enc.clear_buffer(r.u_sum)
        frame = r._frame(self.u_samples, 1, seed)  # noqa: SLF001
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(r.kernel.pipeline))
            cur["R"] = r.res_u
            cur["RT"] = r.rt_obj
            cur["g_frame"] = frame
            pe.dispatch([DISPATCH_W, (w * h + DISPATCH_W - 1) // DISPATCH_W, 1])
        self.u_samples += 1
        k = float(STILL_CACHE_WEIGHT) if r.samples else 0.0
        n = self.u_samples
        wa, wb = k / ((k + n) * max(r.samples, 1)), 1.0 / (k + n)
        raw = float(np.clip((n - STILL_DENOISED) / (STILL_RAW - STILL_DENOISED), 0.0, 1.0))
        if raw < 1.0:  # a few raw paths a pixel are specks that read as a rough surface: filter them until they fade
            self._pass(enc, "still_demod", wa=wa, wb=wb)
            self._pass(enc, "still_mix", src=self._denoise(enc), wa=wa, wb=wb, gain=raw)
        else:
            self._pass(enc, "blend", wa=wa, wb=wb)
        self._pass(enc, "display", src=2)
        self.frames += 1

    def show_linear(self, enc, rgb: np.ndarray | None) -> None:
        """Display a picture made elsewhere (the film preview's): (h, w, 3) linear Rec.709 at this frame's size,
        through the same exposure and view transform. Recorded into ``enc`` (the upload is ordered with the frame).
        None shows the one uploaded last again (no upload)."""
        if rgb is None:
            self._pass(enc, "display", src=2)
            self.frames += 1
            return
        h, w = self.r.height, self.r.width
        if rgb.shape[:2] != (h, w):
            raise ValueError(f"picture {rgb.shape[:2]} is not the frame's {(h, w)}")
        a = np.ones((h, w, 4), np.float32)
        a[..., :3] = rgb
        enc.upload_buffer_data(self.post_bufs["out"], 0, a.reshape(-1))
        self._pass(enc, "display", src=2)
        self.frames += 1

    def frame(self, seed: int | None = None) -> float:
        """Record and run one frame; returns its wall time in ms (CPU record + GPU, with a wait)."""
        t0 = time.perf_counter()
        enc = self.dev.create_command_encoder()
        self.encode(enc, seed)
        self.dev.submit_command_buffer(enc.finish())
        self.dev.wait()
        return (time.perf_counter() - t0) * 1e3

    # -- read back -------------------------------------------------------------------------------------------------
    def image(self) -> np.ndarray:
        """The displayed frame, (h, w, 4) uint8 RGBA, row 0 at the top."""
        return self.img.to_numpy().reshape(self.r.height, self.r.width, 4)

    def linear(self) -> np.ndarray:
        """The denoised radiance, (h, w, 3) float32 linear Rec.709."""
        a = self.post_bufs["out"].to_numpy().view(np.float32).reshape(self.r.height, self.r.width, 4)
        return a[..., :3].copy()

    def noisy(self) -> np.ndarray:
        """This frame's 1-spp cached radiance before the denoiser."""
        return self.r.image()

    def motion(self) -> np.ndarray:
        """Per-pixel motion to the previous frame, (h, w, 2) px (the Vector pass)."""
        return self.post_bufs["o_mv"].to_numpy().view(np.float32).reshape(self.r.height, self.r.width, 2).copy()

    def cache_irradiance(self) -> np.ndarray:
        """(n_entries, 4): irradiance and update count of every cache entry (tests)."""
        return self.rt_bufs["e"].to_numpy().view(np.float32).reshape(-1, 4)[:self.layout.n_entries].copy()
