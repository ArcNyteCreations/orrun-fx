# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke and fire in the Vulkan viewport as a ray-marched volume (``shaders/gas_view.slang``).

The snapshot's ``gas_volume`` (``solvers.gas.GasDomainSolver.volume``: sparse 8^3 leaves, the film renderer's
layout) is uploaded once per gas frame; a light pass stores each voxel's transmittance to the key light and to the
sky (again only when the gas or the light moves); then every view marches it per pixel up to the scene's depth and
composites in place, over Lit's linear HDR or over the flat views' sRGB frame. The look is the Principled Volume
preset that Rendered and the Blender export use (``orrunrender.volume.pyro_volume``), so the views agree.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .raster import SHADERS

# orrunrender.volume.pyro_volume's look (soot scatters a warm grey, fire is a blackbody at ambient + temperature)
SOOT = (0.46, 0.43, 0.40)
ABSORPTION_COLOR = 0.02
ANISOTROPY = 0.3
DENSITY_SCALE = 6.0
FLAME_SCALE = 6.0
STEP_VOXELS = 0.75  # march step; software Vulkan (lavapipe) takes whole voxels
GAS_COLOR_FLAT = 1.6  # the flat views have no exposure: key and sky as plain lights of this strength


def _bb_table() -> np.ndarray:
    from orrunrender import volume as RV

    if RV._BB is None:
        RV._BB = RV._bb_table()
    return RV._BB


def leaf_table(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(leaf table [z][y][x] of rows or -1, its origin, its size) for leaf coordinates ``tiles`` (n, 3)."""
    t = np.asarray(tiles, np.int64).reshape(-1, 3)
    lo = t.min(0)
    dim = t.max(0) + 1 - lo
    leaf = -np.ones(tuple(dim[::-1]), np.int32)
    i = t - lo
    leaf[i[:, 2], i[:, 1], i[:, 0]] = np.arange(len(t), dtype=np.int32)
    return leaf.reshape(-1), lo.astype(np.int32), dim.astype(np.int32)


class GasVolumePass:
    """The gas volume on one device: uploads, the light pass and the per-view march."""

    def __init__(self, device, software: bool = False):
        self.dev = device
        self.software = software
        self._kernels = {}
        self._vol = None  # the snapshot dict the buffers hold
        self._light_key = None
        self.buf = None

    def _kernel(self, name: str):
        k = self._kernels.get(name)
        if k is None:
            prog = self.dev.load_program(str(SHADERS / "gas_view.slang"), [name])
            k = self._kernels[name] = (self.dev.create_compute_kernel(prog), prog)
        return k[0]

    def _upload(self, vol: dict) -> None:
        import slangpy as spy

        if vol is self._vol:
            return
        U = spy.BufferUsage
        dev = self.dev
        n = len(vol["tiles"])
        leaf, lo, dim = leaf_table(vol["tiles"])

        def rows(name):
            a = vol.get(name)
            return (np.zeros(512, np.float32) if a is None
                    else np.ascontiguousarray(np.asarray(a, np.float32).reshape(-1)))

        def sbuf(a, dtype):
            return dev.create_buffer(data=np.ascontiguousarray(a, dtype), usage=U.shader_resource)

        tiles4 = np.zeros((n, 4), np.int32)
        tiles4[:, :3] = vol["tiles"]
        self.buf = SimpleNamespace(
            leaf=sbuf(leaf, np.int32), tiles=sbuf(tiles4, np.int32), dens=sbuf(rows("density"), np.float32),
            temp=sbuf(rows("temperature"), np.float32), flame=sbuf(rows("flame"), np.float32),
            light=dev.create_buffer(size=n * 512 * 8, struct_size=8, usage=U.shader_resource | U.unordered_access),
            bb=sbuf(_bb_table(), np.float32))
        self.info = SimpleNamespace(
            rows=n, lo=lo, dim=dim, org=tuple(map(float, vol["translation"])), vs=float(vol["voxel_size"]),
            ambient=float(vol.get("ambient", 293.15)),
            flags=(1 if vol.get("temperature") is not None else 0) | (2 if vol.get("flame") is not None else 0))
        self._vol = vol
        self._light_key = None

    def _block(self, cur, key_dir, key_col, sky, extra: dict) -> None:
        import slangpy as spy

        b, i = self.buf, self.info
        kab = max(1.0 - ABSORPTION_COLOR ** 0.5, 0.0)
        v = cur["V"]
        vals = {
            "leaf": b.leaf, "tiles": b.tiles, "dens": b.dens, "temp": b.temp, "flame": b.flame, "light": b.light,
            "bb": b.bb, "org": spy.float4(*i.org, i.vs), "lo": spy.int4(*map(int, i.lo), i.rows),
            "dim": spy.int4(*map(int, i.dim), i.flags), "key_dir": spy.float4(*key_dir, 0.0),
            "key_col": spy.float4(*key_col, 0.0), "sky": spy.float4(*sky, 0.0), "col": spy.float4(*SOOT, ANISOTROPY),
            "kab": spy.float4(kab, kab, kab, FLAME_SCALE if i.flags & 2 else 0.0),
            "misc": spy.float4(DENSITY_SCALE, i.ambient, 1.0 if self.software else STEP_VOXELS, 0.0),
            "mode": 0, "pad0": 0, "pad1": 0, "pad2": 0,
        }
        vals.update(extra)
        for k, x in vals.items():
            v[k] = x

    def draw(self, enc, vol: dict | None, dst, depth, view_rect, inv_view_proj, eye, key_dir, key_col, sky,
             linear: bool, frame: int = 0) -> bool:
        """Composite ``vol`` into ``dst`` over ``view_rect`` (x0, y0, w, h), behind the scene's ``depth``.
        ``linear``: ``dst`` is linear HDR (Lit); else sRGB-encoded (flat views). Must run outside a render pass."""
        import slangpy as spy

        if vol is None or not len(vol.get("tiles", ())):
            return False
        self._upload(vol)
        L = np.asarray(key_dir, float)
        L = L / max(np.linalg.norm(L), 1e-9)
        dummy = {"depth": depth, "dst": dst, "inv_view_proj": spy.float4x4(np.eye(4, dtype=np.float32)),
                 "eye": spy.float4(0, 0, 0, 0), "view": spy.int4(0, 0, 0, 0)}
        lkey = tuple(np.round(L, 4))
        if lkey != self._light_key:
            k = self._kernel("gas_light")
            with enc.begin_compute_pass() as cp:
                cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
                self._block(cur, L, key_col, sky, dummy)
                cp.dispatch([self.info.rows * 512, 1, 1])
            self._light_key = lkey
        x0, y0, w, h = map(int, view_rect)
        k = self._kernel("gas_march")
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
            self._block(cur, L, key_col, sky, {
                "depth": depth, "dst": dst, "inv_view_proj": spy.float4x4(np.asarray(inv_view_proj, np.float32)),
                "eye": spy.float4(*map(float, eye), 0.0), "view": spy.int4(x0, y0, w, h),
                "mode": 0 if linear else 1,
                "misc": spy.float4(DENSITY_SCALE, self.info.ambient, 1.0 if self.software else STEP_VOXELS,
                                   float(frame % 64))})
            cp.dispatch([w, h, 1])
        return True
