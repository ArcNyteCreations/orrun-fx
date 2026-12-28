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

from . import programs

FIRE_EXPOSURE = 200.0  # orrunrender.volume's, for soot that glows by Planck's law (test_gas_looks holds them equal)
ANISOTROPY = 0.3  # orrunrender.volume.pyro_volume's
DENSITY_SCALE = 6.0
FLAME_SCALE = 6.0
STEP_VOXELS = 0.75  # march step; software Vulkan (lavapipe) takes whole voxels
GAS_COLOR_FLAT = 1.6  # the flat views have no exposure: key and sky as plain lights of this strength
FLOOR_ALBEDO = 0.5  # the flat views' floor, for the light it bounces up into the smoke

CLOUD_SWEEPS = 96  # most over-relaxation sweeps of a cloud's scattered light (gas_many)

log = logging.getLogger(__name__)


def look_colours(name: str, tint=(1.0, 1.0, 1.0)):
    """(scattering colour, absorption factor max(1 - sqrt(absorption colour), 0) per channel, single-scatter
    albedo) of ``orrunrender.volume.GAS_LOOKS[name]``, its colour times ``tint`` (GasDomain.smoke_color)."""
    from .rendered import gas_looks

    looks = gas_looks()
    col, absorption = looks.get(name, looks["soot"])
    col = tuple(c * float(t) for c, t in zip(col, tint, strict=True))
    kab = tuple(max(1.0 - a ** 0.5, 0.0) for a in absorption)
    ext = [c + max(1.0 - c, 0.0) * k for c, k in zip(col, kab, strict=True)]
    return tuple(col), kab, float(np.mean([c / e for c, e in zip(col, ext, strict=True)]))


def look_medium(name: str, drawn: dict | None = None) -> tuple[float, float]:
    """(extinction per unit density [1/m], anisotropy) of a gas look, as ``orrunrender.volume.pyro_volume`` draws it."""
    from .rendered import gas_media

    drawn = drawn or {}
    scale, aniso = gas_media().get(name, (DENSITY_SCALE, float(drawn.get("smoke_scatter", ANISOTROPY))))
    return scale * float(drawn.get("smoke_opacity", 1.0)), aniso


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


FLASHES = 15
FLASH_COLOUR = (0.80, 0.86, 1.0)


def _lamps(spy, lamps, info) -> list:
    """Lamps in voxels, padded to ``FLASHES``: (x, y, z, share of the light)."""
    at = [spy.float4(*((p[a] - info.org[a]) / info.vs for a in range(3)), p[3]) for p in lamps]
    return at + [spy.float4(0.0, 0.0, 0.0, 0.0)] * (FLASHES - len(at))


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


def leaf_table(tiles: np.ndarray, copies: tuple | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(leaf table [z][y][x] of rows or -1, its origin, its size) for leaf coordinates ``tiles`` (n, 3). ``copies``:
    (more leaf coordinates, the row each of them shows again)."""
    t = np.asarray(tiles, np.int64).reshape(-1, 3)
    rows = np.arange(len(t), dtype=np.int32)
    if copies is not None:
        t = np.concatenate([t, np.asarray(copies[0], np.int64).reshape(-1, 3)])
        rows = np.concatenate([rows, np.asarray(copies[1], np.int32)])
    lo = t.min(0)
    dim = t.max(0) + 1 - lo
    leaf = -np.ones(tuple(dim[::-1]), np.int32)
    i = t - lo
    leaf[i[:, 2], i[:, 1], i[:, 0]] = rows
    return leaf.reshape(-1), lo.astype(np.int32), dim.astype(np.int32)


class GasVolumePass:
    """The gas volume on one device: uploads, the light pass and the per-view march."""

    def __init__(self, device, software: bool = False):
        self.dev = device
        self.software = software
        self._vol = None  # the snapshot dict the buffers hold
        self._light_key = None
        self._flash: tuple = ()  # where the lamps are and their shares of the light, as the buffers hold them
        self.buf = None

    def _kernel(self, name: str):
        """One of the smoke's passes; None while it is being made."""
        return programs.of(self.dev).get(("compute", "gas_view.slang", name))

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
        leaf, lo, dim = leaf_table(tiles, vol.get("copies") if whole else None)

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
            many=dev.create_buffer(size=(n * 512 if vol.get("look") == "cloud" else 1) * 16, struct_size=16,
                                   usage=U.shader_resource | U.unordered_access),
            bb=sbuf(_bb_table(), np.float32))
        soot = vol.get("fire") == "soot" and vol.get("flame") is not None
        self.info = SimpleNamespace(
            rows=n, lo=lo, dim=dim, org=tuple(map(float, vol["translation"])), vs=float(vol["voxel_size"]),
            ambient=float(vol.get("ambient", 293.15)), look=look_colours(str(vol.get("look", "soot")), vol.get("smoke_color", (1.0,) * 3)),
            tint=tuple(map(float, vol.get("flame_tint", (1.0,) * 3))),
            flame=(FIRE_EXPOSURE if soot else FLAME_SCALE) * float(vol.get("flame_brightness", 1.0)),
            medium=look_medium(str(vol.get("look", "soot")), vol),
            cloud=int(vol.get("look") == "cloud"), dark=float(vol.get("dark", 0.0)), period=int(vol.get("period", 0)),
            flags=(1 if vol.get("temperature") is not None else 0) | (2 if vol.get("flame") is not None else 0)
            | (4 if soot else 0))
        self._vol = vol
        self._light_key = None

    def _block(self, cur, key_dir, key_col, sky, extra: dict, ground=(0.0, 0.0, 0.0), shadow=0.0) -> None:
        import slangpy as spy

        b, i = self.buf, self.info
        assert b is not None  # _upload ran
        col, kab, albedo = i.look
        scale, aniso = i.medium
        v = cur["V"]
        vals = {
            "leaf": b.leaf, "tiles": b.tiles, "dens": b.dens, "temp": b.temp, "flame": b.flame, "light": b.light, "glow": b.glow,
            "bb": b.bb, "org": spy.float4(*i.org, i.vs), "lo": spy.int4(*map(int, i.lo), i.rows),
            "dim": spy.int4(*map(int, i.dim), i.flags), "key_dir": spy.float4(*key_dir, 0.0),
            "key_col": spy.float4(*key_col, 0.0), "sky": spy.float4(*sky, 0.0), "col": spy.float4(*col, aniso),
            "kab": spy.float4(*kab, i.flame if i.flags & 2 else 0.0),
            "ground": spy.float4(*ground, shadow),
            # octaves: contribution a = min(albedo, 1/2) each (energy bounded), 4 of them for bright smoke
            "oct": spy.float4(min(albedo, 0.5), 4.0 if albedo > 0.8 else 3.0,
                              1.0 if i.flags & 2 and not i.cloud else 0.0, 0.0),
            "fire_tint": spy.float4(*i.tint, 0.0), "misc": spy.float4(scale, i.ambient, 1.0 if self.software else STEP_VOXELS, 0.0),
            "flash": _lamps(spy, self._flash, i), "flashes": len(self._flash), "period": i.period,
            "flash_col": spy.float4(0.0, 0.0, 0.0, 0.0),
            "mode": 0, "cloud": i.cloud, "parity": 0, "relax": 1.0, "dark": i.dark, "many": b.many,
        }
        vals.update(extra)
        for k, x in vals.items():
            v[k] = x

    def _scatter(self, enc, L, key_col, sky, dummy) -> None:
        """The light that bounces on inside a cloud: sweeps of gas_many until it has crossed the cloud."""
        import slangpy as spy

        span = float(np.sort(self.info.dim)[1]) * 8.0  # voxels across
        sweeps = int(min(max(1.5 * span, 24), CLOUD_SWEEPS))
        relax = 2.0 / (1.0 + np.sin(np.pi / max(span, 4.0)))
        k = self._kernel("gas_many")
        for n in range(2 * sweeps):
            with enc.begin_compute_pass() as cp:
                cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
                self._block(cur, L, key_col, sky, {**dummy, "parity": n & 1, "relax": relax if n > 1 else 1.0})
                cp.dispatch([self.info.rows * 256, 1, 1])

    def draw(self, enc, vol: dict | None, dst, depth, view_rect, inv_view_proj, eye, key_dir, key_col, sky,
             linear: bool, frame: int = 0, floor=(FLOOR_ALBEDO,) * 3, flash=()) -> bool:
        """Composite ``vol`` into ``dst`` over ``view_rect`` (x0, y0, w, h), behind the scene's ``depth``, and
        shade the scene behind with the gas's shadow. ``linear``: ``dst`` is linear HDR (Lit); else sRGB-encoded
        (flat views). ``floor``: the floor's albedo (its bounce lights the smoke from below). ``flash``: up to
        15 lamps inside a cloud, ((x, y, z), watts). Must run outside a
        render pass."""
        import slangpy as spy

        if vol is None or not len(vol.get("tiles", ())):
            return False
        need = ["gas_light", "gas_march", *(["gas_many"] if vol.get("look") == "cloud" else [])]
        if None in [self._kernel(n) for n in need]:
            return False
        self._upload(vol)
        L = np.asarray(key_dir, float)
        L = L / max(np.linalg.norm(L), 1e-9)
        dummy = {"depth": depth, "dst": dst, "inv_view_proj": spy.float4x4(np.eye(4, dtype=np.float32)),
                 "eye": spy.float4(0, 0, 0, 0), "view": spy.int4(0, 0, 0, 0)}
        lkey = tuple(np.round(L, 4))
        total = sum(p for _, p in flash) if self.info.cloud else 0.0
        lamps = tuple((*np.round(at, 1), round(p / total, 2)) for at, p in flash[:FLASHES]) if total > 0.0 else ()
        if lamps and lamps != self._flash:
            self._light_key = None
        self._flash = lamps or self._flash
        if lkey != self._light_key:
            k = self._kernel("gas_light")
            with enc.begin_compute_pass() as cp:
                cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
                self._block(cur, L, key_col, sky, dummy)
                cp.dispatch([self.info.rows * 512, 1, 1])
            if self.info.cloud:
                self._scatter(enc, L, key_col, sky, dummy)
            self._light_key = lkey
        x0, y0, w, h = map(int, view_rect)
        ground, share = ground_radiance(floor, key_col, L, sky)
        glow = tuple(total * c for c in FLASH_COLOUR)
        k = self._kernel("gas_march")
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
            self._block(cur, L, key_col, sky, {
                "depth": depth, "dst": dst, "inv_view_proj": spy.float4x4(np.asarray(inv_view_proj, np.float32)),
                "eye": spy.float4(*map(float, eye), float(np.allclose(inv_view_proj[3, :3], 0.0, atol=1e-12))), "view": spy.int4(x0, y0, w, h),
                "mode": 0 if linear else 1, "flash_col": spy.float4(*glow, 0.0),
                "misc": spy.float4(self.info.medium[0], self.info.ambient, 1.0 if self.software else STEP_VOXELS,
                                   float(frame % 64))}, ground=ground, shadow=share)
            cp.dispatch([w, h, 1])
        return True
