# SPDX-License-Identifier: GPL-3.0-or-later
"""Survey heights from GeoTIFF files, on disk or on a server that serves parts of a file (docs/TERRAIN.md "Real places").

Reads what elevation surveys are published as: one band, strips or tiles, plain, LZW or deflate, with either predictor, in degrees
or in metres (UTM and other projected grids). Only the blocks a place needs are read, so a few kilometres out of a 400 MB
file on a server are a few megabytes.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core import native, progress

_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
_CODE = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I", 16: "Q", 17: "q", 18: "Q"}
_A, _F = 6378137.0, 1 / 298.257222101  # the GRS 80 ellipsoid (WGS 84 differs by a tenth of a millimetre)
_E2 = _F * (2 - _F)
FEET = {9002: 0.3048, 9003: 1200 / 3937}


class SurveyError(ValueError):
    """A file that holds no heights we can read (the message says why)."""


@dataclass
class Survey:
    """An open GeoTIFF: where it lies, and its blocks on demand."""

    read: Callable[[int, int], bytes]
    order: str
    tags: dict[int, Any]
    name: str = ""

    # -- the file ----------------------------------------------------------------------------------------
    @classmethod
    def open(cls, path: str | Path) -> Survey:
        p = Path(path)
        try:
            size = p.stat().st_size
        except OSError as e:
            raise SurveyError(f"can't open {p.name}: {e.strerror or e}") from None

        def read(at: int, n: int) -> bytes:
            with p.open("rb") as f:
                f.seek(at)
                return f.read(min(n, max(size - at, 0)))

        return cls.of(read, p.name)

    @classmethod
    def of(cls, read: Callable[[int, int], bytes], name: str) -> Survey:
        head = read(0, 65536)
        if head[:2] not in (b"II", b"MM"):
            raise SurveyError(f"{name} is not a TIFF file")
        o = "<" if head[:2] == b"II" else ">"
        kind = struct.unpack(o + "H", head[2:4])[0]
        if kind not in (42, 43):
            raise SurveyError(f"{name} is not a TIFF file")
        big = kind == 43
        at = struct.unpack(o + "Q", head[8:16])[0] if big else struct.unpack(o + "I", head[4:8])[0]

        def get(a: int, n: int) -> bytes:
            b = head[a : a + n] if a + n <= len(head) else read(a, n)
            if len(b) < n:
                raise SurveyError(f"{name} ends before its data does")
            return b

        n = struct.unpack(o + ("Q" if big else "H"), get(at, 8 if big else 2))[0]
        if not 0 < n < 4096:
            raise SurveyError(f"{name} is damaged")
        long, first = (20, at + 8) if big else (12, at + 2)
        rows = get(first, n * long)
        tags: dict[int, Any] = {}
        for i in range(n):
            e = rows[i * long : (i + 1) * long]
            tag, typ = struct.unpack(o + "HH", e[:4])
            count = struct.unpack(o + ("Q" if big else "I"), e[4 : 12 if big else 8])[0]
            if typ not in _SIZE or count > 50_000_000:
                continue
            size, room = _SIZE[typ] * count, 8 if big else 4
            raw = e[-room:][:size] if size <= room else get(struct.unpack(o + ("Q" if big else "I"), e[-room:])[0], size)
            tags[tag] = raw.rstrip(b"\0").decode("latin-1") if typ == 2 else struct.unpack(f"{o}{count}{_CODE[typ]}", raw) if typ in _CODE else raw
        s = cls(read, o, tags, name)
        s._check()
        return s

    def _one(self, tag: int, d: Any = None) -> Any:
        v = self.tags.get(tag)
        return d if v is None else v[0] if isinstance(v, tuple) else v

    def _check(self) -> None:
        if self._one(277, 1) != 1:
            raise SurveyError(f"{self.name} is a picture with {self._one(277)} channels, not survey heights")
        if self._one(259, 1) not in (1, 5, 8, 32946):
            raise SurveyError(f"{self.name} is packed in a way that can't be read here (compression {self._one(259)})")
        if 33550 not in self.tags or 33922 not in self.tags:
            raise SurveyError(f"{self.name} doesn't say where it lies (no GeoTIFF position)")
        self.dtype  # noqa: B018 - raises for kinds of number we don't know

    @property
    def shape(self) -> tuple[int, int]:
        return int(self._one(257)), int(self._one(256))

    @property
    def dtype(self) -> np.dtype:
        bits, kind = int(self._one(258, 1)), int(self._one(339, 1))
        t = {(1, 8): "u1", (1, 16): "u2", (1, 32): "u4", (2, 8): "i1", (2, 16): "i2", (2, 32): "i4", (3, 32): "f4", (3, 64): "f8"}.get((kind, bits))
        if t is None:
            raise SurveyError(f"{self.name} holds {bits}-bit numbers of a kind that can't be read here")
        return np.dtype(self.order + t)

    # -- where it lies -----------------------------------------------------------------------------------
    def _keys(self) -> dict[int, int]:
        v = self.tags.get(34735) or ()
        return {v[i]: v[i + 3] for i in range(4, len(v) - 3, 4) if v[i + 1] == 0}

    @property
    def degrees(self) -> bool:
        """Its grid is longitude and latitude, not metres."""
        return self._keys().get(1024, 2 if self._one(33550) < 0.1 else 1) == 2

    @property
    def unit(self) -> float:
        """Metres in one of its units, across the ground."""
        return FEET.get(self._keys().get(3076, 9001), 1.0)

    @property
    def upright(self) -> float:
        """Metres in one of its units of height."""
        return FEET.get(self._keys().get(4099, 9001), 1.0)

    def corner(self) -> tuple[float, float, float, float]:
        """(x, y of the middle of the first sample, its width, its height), in the file's own units."""
        sx, sy = self.tags[33550][:2]
        i, j, _k, x, y = self.tags[33922][:5]
        half = 0.0 if self._keys().get(1025, 1) == 2 else 0.5  # samples are areas unless it says points
        return x + (half - i) * sx, y - (half - j) * sy, sx, sy

    def middle(self) -> tuple[float, float]:
        ny, nx = self.shape
        x, y, sx, sy = self.corner()
        return x + 0.5 * (nx - 1) * sx, y - 0.5 * (ny - 1) * sy

    def size(self) -> tuple[float, float]:
        """Metres across and up."""
        ny, nx = self.shape
        _x, y, sx, sy = self.corner()
        if not self.degrees:
            return nx * sx * self.unit, ny * sy * self.unit
        mx, my = metres_per_degree(y - 0.5 * ny * sy)
        return nx * sx * mx, ny * sy * my

    def step(self) -> float:
        """Metres between samples."""
        w, h = self.size()
        return min(w / self.shape[1], h / self.shape[0])

    # -- heights -----------------------------------------------------------------------------------------
    def block(self, k: int, rows: int, cols: int) -> np.ndarray:
        at, n = self.tags[324 if 324 in self.tags else 273][k], self.tags[325 if 325 in self.tags else 279][k]
        t = self.dtype
        if n == 0:  # left out: nothing was measured there
            return np.full((rows, cols), np.nan)
        raw = self.read(int(at), int(n))
        want, how = rows * cols * t.itemsize, self._one(259, 1)
        if how == 5:
            raw = native.core("tiff_lzw").tiff_lzw(raw, want).tobytes()
        elif how != 1:
            try:
                raw = zlib.decompressobj().decompress(raw, want)
            except zlib.error as e:
                raise SurveyError(f"{self.name} is damaged: {e}") from None
        if len(raw) < want:
            raise SurveyError(f"{self.name} is damaged: a block is too short")
        p = self._one(317, 1)
        if p == 3:  # floats, their bytes sorted by weight and then as differences
            b = np.cumsum(np.frombuffer(raw, np.uint8, want).reshape(rows, -1), axis=1, dtype=np.uint8)
            b = b.reshape(rows, t.itemsize, cols).transpose(0, 2, 1)
            return np.ascontiguousarray(b).view(np.dtype(">" + t.str[1:]))[..., 0].astype(np.float64)
        a = np.frombuffer(raw, t, rows * cols).reshape(rows, cols)
        if p == 2:  # differences of the samples' bits, floats too
            bits = np.dtype(f"u{t.itemsize}")
            a = np.cumsum(a.astype(t.newbyteorder("=")).view(bits), axis=1, dtype=bits).view(t.newbyteorder("="))
        return a.astype(np.float64)

    def window(self, j0: int, i0: int, ny: int, nx: int) -> np.ndarray:
        """Samples (metres; NaN where nothing was measured or outside the file), first row north."""
        H, W = self.shape
        out = np.full((ny, nx), np.nan)
        tiled = 324 in self.tags
        th, tw = (int(self._one(323)), int(self._one(322))) if tiled else (min(int(self._one(278, H)), H), W)
        across = -(-W // tw)
        ja, jb, ia, ib = max(j0, 0) // th, -(-min(j0 + ny, H) // th), max(i0, 0) // tw, -(-min(i0 + nx, W) // tw)
        todo = [(j, i) for j in range(ja, jb) for i in range(ia, ib)]
        for n, (j, i) in enumerate(todo):
            progress.report(n, len(todo), f"Reading {self.name}")
            progress.check()
            rows = th if tiled else min(th, H - j * th)
            b = self.block(j * across + i, rows, tw)
            y0, x0 = j * th, i * tw
            a, c = max(j0, y0), min(j0 + ny, y0 + rows, H)
            d, e = max(i0, x0), min(i0 + nx, x0 + tw, W)
            if a < c and d < e:
                out[a - j0 : c - j0, d - i0 : e - i0] = b[a - y0 : c - y0, d - x0 : e - x0]
        none = str(self._one(42113, "") or "").strip()
        try:
            if none:
                out[np.isclose(out, float(none), rtol=1e-6)] = np.nan
        except ValueError:
            pass
        out[(out < -12000) | (out > 9000 / self.upright)] = np.nan
        return out * self.upright

    def land(self, at: tuple[float, float] | None, wide: float, step: float = 0.0) -> tuple[np.ndarray, float]:
        """A square of land ``wide`` metres across round ``at`` ((longitude, latitude) for a file in degrees, else its own x, y; None:
        its middle), at true size: heights in metres on an even grid (first row south) and the metres between samples."""
        from scipy.ndimage import map_coordinates

        x, y = at or self.middle()
        cx, cy, sx, sy = self.corner()
        step = max(step, self.step(), wide / 4096.0)
        n = int(round(wide / step)) + 1
        q = (np.arange(n) / (n - 1) - 0.5) * wide
        east, north = np.meshgrid(q, q)
        if self.degrees:
            lat = y + north / metres_per_degree(y)[1]
            lon = x + east / metres_per_degree(lat)[0]
        else:
            lon, lat = x + east / self.unit, y + north / self.unit
        gi, gj = (lon - cx) / sx, (cy - lat) / sy
        i0, j0 = int(np.floor(np.min(gi))) - 2, int(np.floor(np.min(gj))) - 2
        a = self.window(j0, i0, int(np.ceil(np.max(gj))) + 3 - j0, int(np.ceil(np.max(gi))) + 3 - i0)
        ok = np.isfinite(a)
        if not ok.any():
            raise SurveyError(f"{self.name} has no heights there")
        if not ok.all():  # holes and what lies past the file take the nearest height
            from scipy.ndimage import distance_transform_edt

            a = a[tuple(distance_transform_edt(~ok, return_distances=False, return_indices=True))]
        return map_coordinates(a, [gj - j0, gi - i0], order=1 if step < 0.75 * self.step() else 3, mode="nearest"), float(wide / (n - 1))


def metres_per_degree(lat):
    """(of longitude, of latitude) at a latitude."""
    p = np.radians(lat)
    w = 1.0 - _E2 * np.sin(p) ** 2
    return np.radians(_A * np.cos(p) / np.sqrt(w)), np.radians(_A * (1.0 - _E2) / w**1.5)


def write(path: str | Path, h: np.ndarray, step: float, x: float = 500000.0, y: float = 4000000.0) -> Path:
    """Heights (first row south) as a plain GeoTIFF in metres (UTM 11 north), for tests and for taking land to other tools."""
    a = np.ascontiguousarray(np.asarray(h, "<f4")[::-1])
    ny, nx = a.shape
    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 26911)
    more = struct.pack("<3d", step, step, 0.0), struct.pack("<6d", 0, 0, 0, x, y + ny * step, 0), struct.pack("<16H", *keys)
    rows = [(256, 4, 1, nx), (257, 4, 1, ny), (258, 3, 1, 32), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 0), (277, 3, 1, 1), (278, 4, 1, ny), (279, 4, 1, a.nbytes),
            (339, 3, 1, 3), (33550, 12, 3, 0), (33922, 12, 6, 1), (34735, 3, 16, 2)]  # fmt: skip
    at = 8 + 2 + 12 * len(rows) + 4
    offs = [at, at + 24, at + 72]
    data = at + 72 + 32
    body = b""
    for t, k, n, v in rows:
        v = data if t == 273 else offs[v] if t in (33550, 33922, 34735) else v
        body += struct.pack("<HHI", t, k, n) + (struct.pack("<HH", v, 0) if k == 3 and n == 1 else struct.pack("<I", v))
    p = Path(path)
    p.write_bytes(b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", len(rows)) + body + b"\0\0\0\0" + b"".join(more) + a.tobytes())
    return p
