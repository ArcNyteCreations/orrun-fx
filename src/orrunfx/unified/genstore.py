# SPDX-License-Identifier: GPL-3.0-or-later
"""Brick generations on disk, by content hash (docs/BRICK_EDITS.md "Scenes").

A scene's brick stores live next to it in ``<scene>.bricks/``:

- ``<hex>.json``: one manifest per store, named by its content hash: the grid and, per level, the chunk ids and
  the sha256 of each chunk;
- ``chunks/<sha256>``: each chunk's bytes (``BrickGen.chunk_bytes``), written once and shared by every store and
  every later save that holds it.

So saving after a sculpt stroke writes the chunks the stroke made and one small manifest, not the store. Loading
checks every chunk against its name and the rebuilt store against its hash, so a damaged or hand-edited file is
refused with the reason, never half read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import tempfile
from pathlib import Path

import numpy as np

from ..core import native
from . import gen as GN

HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MANIFEST = "orrunfx-brick-store"
MANIFEST_VERSION = 2  # 2: per-chunk summaries for out-of-core readers (1 still opens)
READS = (1, 2)
_SUMMARY: dict[str, list] = {}  # chunk digest -> [bricks, bytes, lo, hi, near]; chunks are immutable
_SUMMARY_MAX = 1 << 20


def chunk_summary(raw: bytes) -> list:
    """What an out-of-core reader needs to decide about a chunk without reading it (docs/BRICK_LAYOUT.md
    "Streaming"): its brick count, its size in bytes, the brick-coordinate box of its bricks at its level
    ``[lo, hi)`` and ``near``, the smallest ``|q - 127.5|`` over its distance codes rounded down (0 = it holds the
    surface; 127 = every cell is a full band away)."""
    n = struct.unpack_from("<Q", raw)[0]
    keys = np.frombuffer(raw, "<u8", n, 8).astype(np.uint64)
    lens = np.frombuffer(raw, "<u4", n, 8 + 8 * n).astype(np.int64)
    c = GN.unmorton(keys)
    starts = 8 + 12 * n + np.concatenate([[0], np.cumsum(lens)[:-1]])
    buf = np.frombuffer(raw, np.uint8)
    q = buf[(starts[:, None] + np.arange(GN.PAGE)[None, :]).ravel()].astype(np.float32)
    near = int(np.floor(np.abs(q - 127.5).min()))
    return [int(n), len(raw), c.min(0).tolist(), (c.max(0) + 1).tolist(), near]


def _summary(gen, lv: int, i: int, digest: str) -> list:
    s = _SUMMARY.get(digest)
    if s is None:
        if len(_SUMMARY) >= _SUMMARY_MAX:
            _SUMMARY.clear()
        s = _SUMMARY[digest] = chunk_summary(gen.chunk_bytes(lv, i))
    return s


def folder_for(scene_path: str | Path) -> Path:
    """The folder a scene's brick stores are saved in."""
    p = Path(scene_path)
    return p.with_name(p.name + ".bricks")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def manifest(gen) -> dict:
    return {"format": MANIFEST, "version": MANIFEST_VERSION, "hash": gen.hash(),
            "origin": list(gen.origin), "cell": gen.cell, "band": gen.band, "lipschitz": gen.lipschitz,
            "dense_top": bool(gen.dense_top), "top0": list(gen.top0), "top": list(gen.top),
            "edge_angle": gen.edge_angle,
            "levels": [[[cid, d, *_summary(gen, lv, i, d)] for i, (cid, d) in enumerate(gen.chunk_list(lv))]
                       for lv in range(gen.levels)]}


def save(gen, folder: str | Path) -> dict:
    """Write ``gen`` into ``folder`` (chunks it lacks, then the manifest). Returns what was written."""
    folder = Path(folder)
    h = gen.hash()
    man = manifest(gen)
    have = folder / "chunks"
    wrote = 0
    for lv, chunks in enumerate(man["levels"]):
        for i, (_cid, d, *_s) in enumerate(chunks):
            p = have / d
            if not p.exists():
                _write_bytes(p, gen.chunk_bytes(lv, i))
                wrote += 1
    mp = folder / f"{h.split(':', 1)[1]}.json"
    if not mp.exists():
        _write_bytes(mp, json.dumps(man, separators=(",", ":")).encode())
    return {"hash": h, "chunks_written": wrote, "folder": str(folder)}


def load(folder: str | Path, h: str, use_native: bool | None = None):
    """The generation with content hash ``h`` from ``folder``. Raises ValueError with the reason."""
    if not isinstance(h, str) or not HASH_RE.match(h):
        raise ValueError(f"brick store reference must be sha256:<64 hex digits>, got {h!r}")
    folder = Path(folder)
    mp = folder / f"{h.split(':', 1)[1]}.json"
    try:
        man = json.loads(mp.read_text("utf-8"))
    except FileNotFoundError:
        raise ValueError(f"brick store {h[:19]}... is missing (no {mp.name} in {folder})") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"brick store {h[:19]}... cannot be read: {e}") from None
    if not isinstance(man, dict) or man.get("format") != MANIFEST or man.get("hash") != h:
        raise ValueError(f"{mp.name} is not the manifest of brick store {h[:19]}...")
    if man.get("version") not in READS:
        raise ValueError(f"{mp.name}: brick store version {man.get('version')!r}; update Orrun FX to open it")
    levels = []
    try:
        for chunks in man["levels"]:
            lv = []
            for cid, d, *_s in chunks:
                if not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d):
                    raise ValueError("bad chunk name")
                raw = (folder / "chunks" / d).read_bytes()
                if hashlib.sha256(raw).hexdigest() != d:
                    raise ValueError(f"chunk {d[:12]} is damaged (its bytes do not match its name)")
                lv.append((int(cid), raw))
            levels.append(lv)
        args = ([float(x) for x in man["origin"]], float(man["cell"]), float(man["band"]), float(man["lipschitz"]),
                bool(man["dense_top"]), [int(x) for x in man["top0"]], [int(x) for x in man["top"]],
                None if man["edge_angle"] is None else float(man["edge_angle"]), levels)
        if len(args[0]) != 3 or len(args[5]) != 3 or len(args[6]) != 3:
            raise ValueError("bad grid")
        if native.wants("BrickGen", use_native):
            assert native._core is not None
            g = native._core.BrickGen.from_chunks(*args)
        else:
            g = GN.BrickGen.from_chunks(*args)
        ok = g.hash() == h
    except FileNotFoundError as e:
        raise ValueError(f"brick store {h[:19]}... is missing a chunk ({Path(e.filename).name})") from None
    except (KeyError, TypeError, ValueError, OSError, OverflowError, struct.error) as e:
        raise ValueError(f"brick store {h[:19]}... cannot be read: {e}") from None
    if not ok:
        raise ValueError(f"brick store {h[:19]}... does not match its hash (damaged or edited by hand)")
    return g


def prune(folder: str | Path, keep: set[str]) -> int:
    """Delete manifests not in ``keep`` and chunks no kept manifest names. Returns files removed."""
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    used: set[str] = set()
    removed = 0
    for mp in folder.glob("*.json"):
        h = "sha256:" + mp.stem
        if h not in keep:
            mp.unlink(missing_ok=True)
            removed += 1
            continue
        try:
            man = json.loads(mp.read_text("utf-8"))
            used.update(e[1] for chunks in man["levels"] for e in chunks)
        except (OSError, ValueError, KeyError, TypeError):
            return removed  # an unreadable manifest: keep every chunk
    for c in (folder / "chunks").glob("*") if (folder / "chunks").is_dir() else ():
        if c.name not in used and not c.name.startswith("."):
            c.unlink(missing_ok=True)
            removed += 1
    return removed


# -- out-of-core hooks (docs/BRICK_LAYOUT.md "Streaming") --------------------------------------------------------
class StoreIndex:
    """A store's manifest without its chunks: enough to decide what to read. ``chunks[l]`` lists, per level, each
    chunk's ``(id, digest, bricks, bytes, lo, hi, near)`` (``lo``/``hi`` in level-``l`` brick coordinates; see
    ``chunk_summary``); ``box(l, i)`` gives the world box. Read a chunk with ``read_chunk``. The coarsest level is
    small (a dense top grid at most) and is always read first; a finer chunk not read yet is NONE to a reader, which
    reads the coarser level there (the layout's invariant makes that the right shape, only coarser)."""

    def __init__(self, folder: Path, man: dict, chunks: list):
        self.folder = folder
        self.hash = man["hash"]
        self.origin = [float(x) for x in man["origin"]]
        self.cell = float(man["cell"])
        self.levels = len(man["levels"])
        self.chunks = chunks

    def cell_at(self, lv: int) -> float:
        return self.cell * (1 << lv)

    def box(self, lv: int, i: int) -> tuple[list, list]:
        side = 8 * self.cell_at(lv)
        _cid, _d, _n, _b, lo, hi, _near = self.chunks[lv][i]
        return ([o + a * side for o, a in zip(self.origin, lo, strict=True)],
                [o + a * side for o, a in zip(self.origin, hi, strict=True)])

    def nbytes(self, lv: int | None = None) -> int:
        return sum(c[3] for l_ in ([lv] if lv is not None else range(self.levels)) for c in self.chunks[l_])

    def read_chunk(self, lv: int, i: int) -> bytes:
        """One chunk's bytes, checked against its digest."""
        return _read_chunk(self.folder, self.chunks[lv][i][1])


def _read_chunk(folder: Path, d: str) -> bytes:
    if not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d):
        raise ValueError("bad chunk name")
    raw = (folder / "chunks" / d).read_bytes()
    if hashlib.sha256(raw).hexdigest() != d:
        raise ValueError(f"chunk {d[:12]} is damaged (its bytes do not match its name)")
    return raw


def open_index(folder: str | Path, h: str) -> StoreIndex:
    """The index of store ``h`` in ``folder``, reading only its manifest (a version-1 manifest has no summaries:
    they are worked out from its chunks once)."""
    if not isinstance(h, str) or not HASH_RE.match(h):
        raise ValueError(f"brick store reference must be sha256:<64 hex digits>, got {h!r}")
    folder = Path(folder)
    mp = folder / f"{h.split(':', 1)[1]}.json"
    try:
        man = json.loads(mp.read_text("utf-8"))
    except FileNotFoundError:
        raise ValueError(f"brick store {h[:19]}... is missing (no {mp.name} in {folder})") from None
    if not isinstance(man, dict) or man.get("format") != MANIFEST or man.get("hash") != h or man.get(
            "version") not in READS:
        raise ValueError(f"{mp.name} is not a manifest this build reads")
    chunks = []
    for entries in man["levels"]:
        lv = []
        for e in entries:
            if len(e) == 7:
                lv.append((int(e[0]), e[1], int(e[2]), int(e[3]), list(e[4]), list(e[5]), int(e[6])))
            else:  # version 1
                cid, d = e[0], e[1]
                lv.append((int(cid), d, *chunk_summary(_read_chunk(folder, d))))
        chunks.append(lv)
    return StoreIndex(folder, man, chunks)
