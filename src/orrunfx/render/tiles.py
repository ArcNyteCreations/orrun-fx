# SPDX-License-Identifier: GPL-3.0-or-later
"""Large pictures in tiles, and stopped renders that go on where they were (docs/RENDERING.md "Large stills").

A picture too large for the graphics card is drawn tile by tile: each tile takes the samples the whole picture takes there, so
the tiles fit without a seam, and the denoiser sees them put together. While a picture renders, what its samples add up to is kept
beside it in ``.<picture>.part``; the same scene with the same settings goes on from there, and the folder goes when the picture
is done. What the picture is of is told apart by its content (``content_key``), so a changed scene starts over."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

MOST_BYTES = 6 << 30  # what the sums of one tile may take on the card before a picture is split by itself
SUMS = 16 + 16 + 48 + 32  # bytes a pixel: the sum, half of it (adaptive), film alpha, guides
PASSES = 10 * 16  # with an EXR: the light passes ...
FIRST_HIT = 260  # ... and what the first surface is (the depth, normal and matte passes, made at the end)
SAVE_EVERY = 60.0  # seconds
SAVE_SHARE = 0.02  # of the time at most


def split(width: int, height: int, tile: int = 0, layers: bool = False, groups: int = 0, most: int = MOST_BYTES) -> tuple[int, int, list[tuple[int, int]]]:
    """(tile width, tile height, the corners of the tiles, in reading order). ``tile``: the longest a side may be; 0 splits only
    what is too large. All tiles are one size, so one renderer draws them all: the last ones may reach past the picture."""
    each = SUMS + (PASSES + FIRST_HIT + 16 * groups if layers else 0)
    if tile > 0:
        nx, ny = math.ceil(width / tile), math.ceil(height / tile)
    else:
        nx = ny = 1
        while math.ceil(width / nx) * math.ceil(height / ny) * each > most:
            if width / nx > height / ny:
                nx += 1
            else:
                ny += 1
    w, h = math.ceil(width / nx), math.ceil(height / ny)
    return w, h, [(x * w, y * h) for y in range(ny) for x in range(nx) if x * w < width and y * h < height]


def part_of(scene, x: int, y: int, w: int, h: int):
    """``scene`` seen through the tile of its picture at (x, y)."""
    from orrunrender.lens import CameraFilm

    def cut(cam):
        if cam is None:
            return None
        film = copy.copy(cam.film) if cam.film is not None else CameraFilm()
        x0, y0, fw, fh = film.region or (0, 0, cam.width, cam.height)
        film.region = (x0 + x, y0 + y, fw, fh)
        return replace(cam, width=w, height=h, film=film)

    out = copy.copy(scene)
    out.camera, out.camera_prev, out.camera_next = cut(scene.camera), cut(scene.camera_prev), cut(scene.camera_next)
    return out


def put(whole: np.ndarray | None, a: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Tile ``a`` in its place in the ``whole`` picture (made when None)."""
    if whole is None:
        whole = np.zeros((height, width, *a.shape[2:]), a.dtype)
    h, w = min(a.shape[0], height - y), min(a.shape[1], width - x)
    whole[y:y + h, x:x + w] = a[:h, :w]
    return whole


def files_of(scene) -> list:
    """What the files hold that the scene's lamps name (their pictures and light profiles): the names stay when they are edited."""
    out = []
    for lamp in scene.lamps:
        fx = getattr(lamp, "fx", None)
        for name in () if fx is None else (fx.ies, getattr(fx.pattern, "image", "")):
            try:
                if isinstance(name, str | Path) and name and Path(name).is_file():
                    out.append(hashlib.blake2b(Path(name).read_bytes(), digest_size=16).digest())
            except (OSError, ValueError):
                continue
    return out


# -- the same picture ------------------------------------------------------------------------------------------------------
def content_key(*things) -> str:
    """A name for what ``things`` hold, the same in every process: numbers, arrays and the public fields of objects. Fields that
    start with ``_`` are what drawing works out from the others."""
    out = hashlib.blake2b(digest_size=16)
    seen: dict[int, int] = {}
    keep = []  # (an id is only a name while its object lives)

    def add(v: Any) -> None:
        if v is None or isinstance(v, bool | int | float | complex | str | bytes | np.generic):
            b = v if isinstance(v, bytes) else repr(v.item() if isinstance(v, np.generic) else v).encode()
            out.update(f"{type(v).__name__}{len(b)}:".encode() + b)
            return
        if isinstance(v, Enum | type) or callable(v) and hasattr(v, "__qualname__"):
            out.update(f"n:{v if isinstance(v, Enum) else v.__module__ + v.__qualname__};".encode())
            return
        if id(v) in seen:
            out.update(f"@{seen[id(v)]};".encode())
            return
        seen[id(v)] = len(seen)
        keep.append(v)
        if isinstance(v, np.ndarray):
            out.update(f"a{v.dtype.str}{v.shape};".encode())
            if v.dtype.hasobject:
                add(v.tolist())
            else:
                out.update(np.ascontiguousarray(v).data if v.size else b"")
        elif isinstance(v, dict):
            out.update(f"d{len(v)};".encode())
            for k, x in v.items():
                add(k)
                add(x)
        elif isinstance(v, set | frozenset):
            out.update(f"s{sorted(content_key(x) for x in v)};".encode())
        elif isinstance(v, list | tuple):
            out.update(f"l{len(v)};".encode())
            for x in v:
                add(x)
        else:
            fields = dict(getattr(v, "__dict__", None) or {})
            for c in type(v).__mro__:
                slots = c.__dict__.get("__slots__", ())
                fields.update({k: getattr(v, k) for k in ((slots,) if isinstance(slots, str) else slots) if hasattr(v, k)})
            out.update(f"o{type(v).__module__}.{type(v).__qualname__};".encode())
            for k in sorted(fields):
                if not k.startswith("_"):
                    add(k)
                    add(fields[k])

    for t in things:
        add(t)
    return out.hexdigest()


@dataclass
class Progress:
    """What is kept of a picture while it renders, in ``folder``. ``key``: called once, when there is something to compare or save."""

    folder: Path
    key: Any
    _key: str = ""
    _next: float = 0.0

    def _name(self) -> str:
        self._key = self._key or self.key()
        return self._key

    def _file(self, tile: int) -> Path:
        return self.folder / f"tile_{tile:03d}.npz"

    def load(self, tile: int = 0) -> tuple[dict, float] | None:
        """(the renderer's state, the seconds it took) of a tile; None: nothing kept, or of another picture."""
        self._next = time.monotonic() + SAVE_EVERY
        try:
            if json.loads((self.folder / "picture.json").read_text(encoding="utf-8"))["key"] != self._name():
                self.clear()
                return None
            with np.load(self._file(tile), allow_pickle=False) as f:
                got = {k: f[k] for k in f.files}
            return got, float(got.pop("seconds"))
        except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile_error()):
            return None

    def due(self) -> bool:
        return time.monotonic() >= self._next

    def save(self, tile: int, state: dict, seconds: float) -> None:
        """Keep a tile's state. A full or read-only disk stops no render: it goes on without."""
        t0 = time.monotonic()
        tmp = self.folder / "saving.npz"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "picture.json").write_text(json.dumps({"key": self._name()}), encoding="utf-8")
            with open(tmp, "wb") as fh:
                np.savez(fh, **state, seconds=np.float64(seconds))
            os.replace(tmp, self._file(tile))
        except OSError:
            tmp.unlink(missing_ok=True)
        now = time.monotonic()
        self._next = now + max(SAVE_EVERY, (now - t0) / SAVE_SHARE)

    def clear(self) -> None:
        """The picture is done, or another one: what was kept goes (only files of ours)."""
        try:
            for p in (*self.folder.glob("tile_*.npz"), self.folder / "saving.npz", self.folder / "picture.json"):
                p.unlink(missing_ok=True)
            self.folder.rmdir()
        except OSError:
            pass


def zipfile_error():
    import zipfile

    return zipfile.BadZipFile


def folder_for(path) -> Path:
    """Where the progress of the picture ``path`` is kept."""
    p = Path(path)
    return p.with_name(f".{p.name}.part")
