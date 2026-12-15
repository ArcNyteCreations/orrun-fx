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

from ..core import native
from . import gen as GN

HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MANIFEST = "orrunfx-brick-store"
MANIFEST_VERSION = 1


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
            "levels": [[[cid, d] for cid, d in gen.chunk_list(lv)] for lv in range(gen.levels)]}


def save(gen, folder: str | Path) -> dict:
    """Write ``gen`` into ``folder`` (chunks it lacks, then the manifest). Returns what was written."""
    folder = Path(folder)
    h = gen.hash()
    man = manifest(gen)
    have = folder / "chunks"
    wrote = 0
    for lv, chunks in enumerate(man["levels"]):
        for i, (_cid, d) in enumerate(chunks):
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
    if man.get("version") != MANIFEST_VERSION:
        raise ValueError(f"{mp.name}: brick store version {man.get('version')!r}; update Orrun FX to open it")
    levels = []
    try:
        for chunks in man["levels"]:
            lv = []
            for cid, d in chunks:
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
            used.update(d for chunks in man["levels"] for _, d in chunks)
        except (OSError, ValueError, KeyError, TypeError):
            return removed  # an unreadable manifest: keep every chunk
    for c in (folder / "chunks").glob("*") if (folder / "chunks").is_dir() else ():
        if c.name not in used and not c.name.startswith("."):
            c.unlink(missing_ok=True)
            removed += 1
    return removed
