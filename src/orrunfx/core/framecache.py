# SPDX-License-Identifier: GPL-3.0-or-later
"""Crash-safe frame cache: an append-only file of checksummed records, written as a sim runs.

A crash, a kill or a power cut at any moment keeps every frame that was committed before it; reopening the
file for writing drops the unfinished frame and carries on. The compiled core (``orrunfx_core.CacheWriter``
and ``CacheReader``, native/orrunfx-core/src/cache.rs) does the work: parts compress in parallel with the GIL
released. docs/NATIVE_CORE.md, "Frame cache", has the layout.

    w = open_writer("shot.orc")
    w.write_array(12, "fluid/P", positions)
    w.commit(12)
    r = open_reader("shot.orc")
    r.read_array(12, "fluid/P")
"""

from __future__ import annotations

import json

import numpy as np

from . import native

CHUNK_ROWS = 65536


# -- numpy arrays in and out ------------------------------------------------------------------------------
class Writer:
    def __init__(self, impl):
        self._w = impl

    @property
    def kept_frames(self) -> list[int]:
        return list(self._w.kept_frames)

    @property
    def bytes_written(self) -> int:
        return int(self._w.bytes_written)

    def write_array(self, frame: int, name: str, a) -> None:
        a = np.asarray(a)
        if not a.flags.c_contiguous:
            a = a.copy(order="C")  # (np.ascontiguousarray would turn a 0-d array into 1-d)
        if a.dtype.hasobject:
            raise TypeError(f"{name}: object arrays cannot be cached")
        self._w.write(int(frame), name, a.dtype.str, [int(s) for s in a.shape], a.reshape(-1).view(np.uint8))

    def commit(self, frame: int) -> None:
        self._w.commit(int(frame))

    def meta(self, obj) -> None:
        self._w.meta(json.dumps(obj))

    def close(self) -> None:
        self._w.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Reader:
    def __init__(self, impl):
        self._r = impl

    def frames(self) -> list[int]:
        return list(self._r.frames())

    def names(self, frame: int) -> list[str]:
        return list(self._r.names(int(frame)))

    def metas(self) -> list[dict]:
        return [json.loads(m) for m in self._r.metas()]

    def read_array(self, frame: int, name: str) -> np.ndarray:
        dtype, shape = self._r.info(int(frame), name)
        return np.asarray(self._r.read(int(frame), name)).view(np.dtype(dtype)).reshape(shape)


def open_writer(path, codec: str = "zstd", level: int = 1, chunk_rows: int = CHUNK_ROWS) -> Writer:
    """A writer on ``path`` (created, or continued after its last committed frame)."""
    return Writer(native.core("CacheWriter").CacheWriter(str(path), codec, level, chunk_rows))


def open_reader(path) -> Reader:
    """A reader of the committed frames in ``path``."""
    return Reader(native.core("CacheReader").CacheReader(str(path)))
