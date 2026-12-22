# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke and fire in the Vulkan viewport as a ray-marched volume (``shaders/gas_view.slang``).

The snapshot's ``gas_volume`` (``solvers.gas.GasDomainSolver.volume``: sparse 8^3 leaves, the film renderer's
layout) is uploaded once per gas frame; a light pass stores each voxel's transmittance to the key light and to the
sky and to the ground, and the fire's glow (again only when the gas or the light moves); then every view marches
it per pixel up to the scene's depth, darkens the scene behind by the gas's shadow and composites in place, over
Lit's linear HDR or over the flat views' sRGB frame. The look is the Principled Volume preset that Rendered uses
(``orrunrender.volume.pyro_volume``, ``GAS_LOOKS``: "soot" or "smoke" from the Gas Domain), so the views agree.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from .raster import SHADERS

FIRE_EXPOSURE = 40.0  # orrunrender.volume's, for soot that glows by Planck's law (test_gas_looks holds them equal)
ANISOTROPY = 0.3  # orrunrender.volume.pyro_volume's
DENSITY_SCALE = 6.0
FLAME_SCALE = 6.0
STEP_VOXELS = 0.75  # march step; software Vulkan (lavapipe) takes whole voxels
GAS_COLOR_FLAT = 1.6  # the flat views have no exposure: key and sky as plain lights of this strength
FLOOR_ALBEDO = 0.5  # the flat views' floor, for the light it bounces up into the smoke

log = logging.getLogger(__name__)


def look_colours(name: str):
    """(scattering colour, absorption factor max(1 - sqrt(absorption colour), 0) per channel, single-scatter
    albedo) of ``orrunrender.volume.GAS_LOOKS[name]``."""
    from .rendered import gas_looks

    looks = gas_looks()
    col, absorption = looks.get(name, looks["soot"])
    kab = tuple(max(1.0 - a ** 0.5, 0.0) for a in absorption)
    ext = [c + max(1.0 - c, 0.0) * k for c, k in zip(col, kab, strict=True)]
    return tuple(col), kab, float(np.mean([c / e for c, e in zip(col, ext, strict=True)]))


def ground_radiance(floor_rgb, key_col, key_dir, sky):
    """Radiance of a lit diffuse floor (what bounces up into the smoke) and the key light's share of its light (the
    share the gas's shadow takes off): floor albedo x (E_key cos + pi L_sky) / pi."""
    L = np.asarray(key_dir, float)
    cos = max(float(L[2] / max(np.linalg.norm(L), 1e-9)), 0.0)
    e_key = np.asarray(key_col, float) * cos
    e_sky = np.pi * np.asarray(sky, float)
    g = np.asarray(floor_rgb, float) * (e_key + e_sky) / np.pi
    share = float(e_key.mean() / max((e_key + e_sky).mean(), 1e-9))
    return tuple(map(float, g)), share


def _bb_table() -> np.ndarray:
    from .rendered import blackbody_table

    return blackbody_table()


LEAF_CAP = 1 << 24  # entries in the viewport's dense leaf table (64 MB); open smoke can spread past any box


def leaf_window(tiles: np.ndarray, cap: int = LEAF_CAP) -> np.ndarray:
    """Indices of the tiles the viewport draws: all of them while their bounding box fits ``cap`` table
    entries, else those in the largest cube around their median tile that does (smoke far from the main
    body is then left out of the viewport only; bakes and renders keep every tile)."""
    t = np.asarray(tiles, np.int64).reshape(-1, 3)
    if len(t) == 0 or int(np.prod(t.max(0) + 1 - t.min(0))) <= cap:
        return np.arange(len(t))
    half = max(int(round(cap ** (1 / 3))) // 2 - 1, 0)
    mid = np.median(t, 0).astype(np.int64)
    keep = np.flatnonzero(np.all(np.abs(t - mid) <= half, 1))
    log.warning("gas viewport: smoke spreads over %s tiles; drawing the %d of %d tiles around its middle",
                (t.max(0) + 1 - t.min(0)).tolist(), len(keep), len(t))
    return keep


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
        all_tiles = np.asarray(vol["tiles"]).reshape(-1, 3)
        keep = leaf_window(all_tiles)
        whole = len(keep) == len(all_tiles)
        tiles = all_tiles if whole else all_tiles[keep]
        n = len(tiles)
        leaf, lo, dim = leaf_table(tiles)

        def rows(name):
            a = vol.get(name)
            if a is None:
                return np.zeros(512, np.float32)
            a = np.asarray(a, np.float32).reshape(len(all_tiles), -1)
            return np.ascontiguousarray((a if whole else a[keep]).reshape(-1))

        def sbuf(a, dtype):
            return dev.create_buffer(data=np.ascontiguousarray(a, dtype), usage=U.shader_resource)

        tiles4 = np.zeros((n, 4), np.int32)
        tiles4[:, :3] = tiles
        self.buf = SimpleNamespace(
            leaf=sbuf(leaf, np.int32), tiles=sbuf(tiles4, np.int32), dens=sbuf(rows("density"), np.float32),
            temp=sbuf(rows("temperature"), np.float32), flame=sbuf(rows("flame"), np.float32),
            light=dev.create_buffer(size=n * 512 * 16, struct_size=16, usage=U.shader_resource | U.unordered_access),
            glow=dev.create_buffer(size=n * 512 * 16, struct_size=16, usage=U.shader_resource | U.unordered_access),
            bb=sbuf(_bb_table(), np.float32))
        soot = vol.get("fire") == "soot" and vol.get("flame") is not None
        self.info = SimpleNamespace(
            rows=n, lo=lo, dim=dim, org=tuple(map(float, vol["translation"])), vs=float(vol["voxel_size"]),
            ambient=float(vol.get("ambient", 293.15)), look=look_colours(str(vol.get("look", "soot"))),
            flame=(FIRE_EXPOSURE if soot else FLAME_SCALE) * float(vol.get("flame_brightness", 1.0)),
            flags=(1 if vol.get("temperature") is not None else 0) | (2 if vol.get("flame") is not None else 0)
            | (4 if soot else 0))
        self._vol = vol
        self._light_key = None

    def _block(self, cur, key_dir, key_col, sky, extra: dict, ground=(0.0, 0.0, 0.0), shadow=0.0) -> None:
        import slangpy as spy

        b, i = self.buf, self.info
        assert b is not None  # _upload ran
        col, kab, albedo = i.look
        v = cur["V"]
        vals = {
            "leaf": b.leaf, "tiles": b.tiles, "dens": b.dens, "temp": b.temp, "flame": b.flame, "light": b.light, "glow": b.glow,
            "bb": b.bb, "org": spy.float4(*i.org, i.vs), "lo": spy.int4(*map(int, i.lo), i.rows),
            "dim": spy.int4(*map(int, i.dim), i.flags), "key_dir": spy.float4(*key_dir, 0.0),
            "key_col": spy.float4(*key_col, 0.0), "sky": spy.float4(*sky, 0.0), "col": spy.float4(*col, ANISOTROPY),
            "kab": spy.float4(*kab, i.flame if i.flags & 2 else 0.0),
            "ground": spy.float4(*ground, shadow),
            # octaves: contribution a = min(albedo, 1/2) each (energy bounded), 4 of them for bright smoke
            "oct": spy.float4(min(albedo, 0.5), 4.0 if albedo > 0.8 else 3.0, 1.0 if i.flags & 2 else 0.0, 0.0),
            "misc": spy.float4(DENSITY_SCALE, i.ambient, 1.0 if self.software else STEP_VOXELS, 0.0),
            "mode": 0, "pad0": 0, "pad1": 0, "pad2": 0,
        }
        vals.update(extra)
        for k, x in vals.items():
            v[k] = x

    def draw(self, enc, vol: dict | None, dst, depth, view_rect, inv_view_proj, eye, key_dir, key_col, sky,
             linear: bool, frame: int = 0, floor=(FLOOR_ALBEDO,) * 3) -> bool:
        """Composite ``vol`` into ``dst`` over ``view_rect`` (x0, y0, w, h), behind the scene's ``depth``, and
        shade the scene behind with the gas's shadow. ``linear``: ``dst`` is linear HDR (Lit); else sRGB-encoded
        (flat views). ``floor``: the floor's albedo (its bounce lights the smoke from below). Must run outside a
        render pass."""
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
        ground, share = ground_radiance(floor, key_col, L, sky)
        k = self._kernel("gas_march")
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
            self._block(cur, L, key_col, sky, {
                "depth": depth, "dst": dst, "inv_view_proj": spy.float4x4(np.asarray(inv_view_proj, np.float32)),
                "eye": spy.float4(*map(float, eye), 0.0), "view": spy.int4(x0, y0, w, h),
                "mode": 0 if linear else 1,
                "misc": spy.float4(DENSITY_SCALE, self.info.ambient, 1.0 if self.software else STEP_VOXELS,
                                   float(frame % 64))}, ground=ground, shadow=share)
            cp.dispatch([w, h, 1])
        return True
