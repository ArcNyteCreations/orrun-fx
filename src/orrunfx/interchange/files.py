# SPDX-License-Identifier: GPL-3.0-or-later
"""Writing a file whole or not at all, and knowing when one has changed."""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from urllib.parse import unquote


@contextmanager
def whole(path: Path) -> Generator[BinaryIO]:
    """A file to write that takes ``path``'s place only when the block ends well."""
    tmp = path.with_name(f".{path.name}.partial")
    try:
        with open(tmp, "wb") as f:
            yield f
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def replace_file(path: Path, data: bytes | Iterable[bytes]) -> None:
    """Put ``data`` (or its parts in order) at ``path``; a failure leaves what was there."""
    with whole(path) as f:
        for part in (data,) if isinstance(data, bytes) else data:
            f.write(part)


def stamp(path: str | Path) -> tuple:
    """What tells one version of a file from the next."""
    try:
        st = os.stat(path)
        return str(path), st.st_size, st.st_mtime_ns
    except OSError:
        return str(path), 0, 0


_PARTS: dict[str, tuple[tuple, tuple[str, ...]]] = {}  # file -> (its parts' stamps when it was opened, the parts)


def parts(path: str | Path) -> tuple[str, ...]:
    """The scene file and the other files its shapes are read from: a USD's layers, a .gltf's buffers. A file is opened
    again for this only when one of them has changed."""
    key = str(path)
    had = _PARTS.get(key)
    if had is not None and had[0] == tuple(map(stamp, had[1])):
        return had[1]
    got = (key, *sorted(_others(Path(path))))
    if len(_PARTS) > 256:
        _PARTS.clear()
    _PARTS[key] = (tuple(map(stamp, got)), got)
    return got


def _others(path: Path) -> set[str]:
    ext = path.suffix.lower()
    try:
        if ext in (".usd", ".usda", ".usdc"):
            from pxr import Usd

            stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
            stage.Reload()
            found = {x.realPath for x in stage.GetUsedLayers() if x.realPath and os.path.isfile(x.realPath)}
        elif ext == ".gltf":
            uris = [str(b.get("uri", "")) for b in json.loads(path.read_text("utf-8")).get("buffers", [])]
            found = {str(path.parent / unquote(u)) for u in uris if u and not u.startswith("data:")}
        else:
            return set()
    except Exception:  # noqa: BLE001 - a damaged file: reading it says what is wrong
        return set()
    return {f for f in found if os.path.abspath(f) != os.path.abspath(path)}
