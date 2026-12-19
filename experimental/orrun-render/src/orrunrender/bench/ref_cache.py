# SPDX-License-Identifier: GPL-3.0-or-later
"""A disk cache for reference renders (Cycles, Mitsuba) in the gates.

The references don't change between nights unless their scene, settings, the reference renderer or our adapter
does, and they take most of a gate's GPU time (the FR7 nightly: ~2-3 h, nearly all of it Cycles and Mitsuba).
The PC has one 4090 (owner 2026-12-17: nothing that doesn't need it should take a GPU run), so a gate renders a
reference once and reads it back on later runs.

Off unless ``ORRUN_REF_CACHE`` names a folder (slang-render.yml sets it on the PC). The key is a SHA-256 over the
pickled scene and settings, the reference renderer's version and the source of the code that turns the scene
into the reference renderer's input; a change to any of them renders afresh. Entries unused for 30 days go.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import pickle
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")
MAX_AGE_DAYS = 30


def folder() -> Path | None:
    p = os.environ.get("ORRUN_REF_CACHE", "")
    return Path(p) if p else None


def version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


def source(*objs) -> str:
    """The source of modules or functions: part of a key, so an adapter change renders afresh."""
    return "\n".join(inspect.getsource(o) for o in objs)


def key(kind: str, *parts: Any) -> str:
    h = hashlib.sha256(kind.encode())
    for p in parts:
        h.update(p if isinstance(p, bytes) else pickle.dumps(p, protocol=4))
    return h.hexdigest()


def file_digest(path: str | Path) -> str:
    """A file's contents, or every file under a folder (a glTF and its buffers and textures)."""
    p = Path(path)
    if p.is_file() and p.suffix == ".gltf":
        p = p.parent  # its buffers and textures sit beside it
    files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def cached(kind: str, k: str, render: Callable[[], T], log=print) -> T:
    """``render()``'s result, from the cache when an entry for ``k`` exists, else rendered and stored."""
    d = folder()
    if d is None:
        return render()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{kind}-{k[:32]}.pkl"
    if path.exists():
        try:
            with path.open("rb") as f:
                out = pickle.load(f)
            os.utime(path)  # recently used: kept by the pruning below
            log(f"reference {kind}: cached ({path.name})")
            return out
        except (OSError, pickle.UnpicklingError, EOFError):
            path.unlink(missing_ok=True)
    out = render()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=4)
    tmp.replace(path)
    _prune(d)
    return out


def _prune(d: Path) -> None:
    cutoff = time.time() - MAX_AGE_DAYS * 86400
    for f in d.glob("*.pkl"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass
