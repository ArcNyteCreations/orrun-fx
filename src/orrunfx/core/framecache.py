# SPDX-License-Identifier: GPL-3.0-or-later
"""Crash-safe frame cache: an append-only file of checksummed records, written as a sim runs.

A crash, a kill or a power cut at any moment keeps every frame that was committed before it; reopening the
file for writing drops the unfinished frame and carries on. The compiled core (``orrunfx_core.CacheWriter``
and ``CacheReader``, native/orrunfx-core/src/cache.rs) does the work when installed: parts compress in
parallel with the GIL released. Without it the pure-Python twin below writes and reads the same format
(byte for byte with the raw codec). docs/NATIVE_CORE.md, "Frame cache", has the layout.

    w = open_writer("shot.orc")
    w.write_array(12, "fluid/P", positions)
    w.commit(12)
    r = open_reader("shot.orc")
    r.read_array(12, "fluid/P")
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path

import numpy as np

from . import native

MAGIC = b"ORC1"
KIND_ARRAY, KIND_COMMIT, KIND_META = 1, 2, 3
_FIXED = struct.Struct("<4sB3xIQ")  # magic, kind, pad, header_len, payload_len
MAX_HEADER = 1 << 20
CHUNK_ROWS = 65536

try:  # Python 3.14+
    from compression import zstd as _zstd
except ImportError:
    _zstd = None


def _header(obj) -> bytes:
    # the same bytes serde_json writes: sorted keys, no spaces, UTF-8
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _item_size(dtype: str) -> int:
    try:
        return max(1, int(dtype.lstrip("<>|=")[1:]))
    except ValueError:
        return 1


def _shuffle(raw, k: int) -> bytes:
    """Byte j of every item together (see shuffle() in cache.rs)."""
    a = np.frombuffer(raw, dtype=np.uint8)
    return a.reshape(-1, k).T.tobytes() if k > 1 and len(a) % k == 0 else a.tobytes()


def _unshuffle(raw: bytes, k: int) -> bytes:
    a = np.frombuffer(raw, dtype=np.uint8)
    return a.reshape(k, -1).T.tobytes() if k > 1 and len(a) % k == 0 else raw


def _record(kind: int, header: bytes, payload: bytes | memoryview) -> list:
    fixed = _FIXED.pack(MAGIC, kind, len(header), len(payload))
    crc = zlib.crc32(payload, zlib.crc32(header, zlib.crc32(fixed[4:])))
    return [fixed, header, payload, struct.pack("<I", crc)]


def _scan(f) -> tuple[list[tuple[int, dict, int, int, int]], int]:
    """(kind, header, payload offset, payload length, end) of every good record, and the end of the last
    commit."""
    f.seek(0, os.SEEK_END)
    size = f.tell()
    f.seek(0)
    at, out, keep = 0, [], 0
    while at + _FIXED.size <= size:
        fixed = f.read(_FIXED.size)
        if len(fixed) < _FIXED.size:
            break
        magic, kind, hlen, plen = _FIXED.unpack(fixed)
        end = at + _FIXED.size + hlen + plen + 4
        if magic != MAGIC or kind not in (1, 2, 3) or hlen > MAX_HEADER or end > size:
            break
        head = f.read(hlen)
        crc = zlib.crc32(head, zlib.crc32(fixed[4:]))
        left = plen
        while left:
            piece = f.read(min(left, 1 << 20))
            if not piece:
                break
            crc = zlib.crc32(piece, crc)
            left -= len(piece)
        tail = f.read(4)
        if left or len(tail) < 4 or struct.unpack("<I", tail)[0] != crc:
            break
        try:
            h = json.loads(head)
        except ValueError:
            break
        out.append((kind, h, at + _FIXED.size + hlen, plen, end))
        if kind == KIND_COMMIT:
            keep = end
        at = end
    return out, keep


class PyCacheWriter:
    """The pure-Python twin of orrunfx_core.CacheWriter (same records, same bytes with codec "raw")."""

    def __init__(self, path, codec: str = "zstd", level: int = 1, chunk_rows: int = CHUNK_ROWS):
        if codec not in ("raw", "zstd"):
            raise ValueError(f"codec must be raw or zstd, not {codec!r}")
        if codec == "zstd" and _zstd is None:
            codec = "raw"  # Python before 3.14 has no zstd: write raw (any reader can read it)
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be above 0")
        self.path, self.codec, self.level, self.chunk_rows = Path(path), codec, level, chunk_rows
        self._f = open(self.path, "a+b")
        found, keep = _scan(self._f)
        self._f.truncate(keep)
        self._f.seek(keep)
        self.bytes_written = keep
        self.kept_frames = [h["frame"] for k, h, _, _, e in found if k == KIND_COMMIT and e <= keep]

    def _put(self, parts: list) -> None:
        for b in parts:
            self._f.write(b)
            self.bytes_written += len(b)

    def write(self, frame: int, name: str, dtype: str, shape: list[int], data) -> None:
        buf = memoryview(np.ascontiguousarray(data).reshape(-1).view(np.uint8))
        nrows = 1 if not shape else int(shape[0])
        if nrows and len(buf) % nrows:
            raise ValueError(f"{len(buf)} bytes do not split into {nrows} rows")
        row = len(buf) // nrows if nrows else 0
        parts = max(1, -(-nrows // self.chunk_rows))
        item = _item_size(dtype)
        for p in range(parts):
            r0 = p * self.chunk_rows
            n = min(nrows - r0, self.chunk_rows) if nrows else 0
            raw = buf[r0 * row:(r0 + n) * row] if nrows else buf
            shuf = item if self.codec == "zstd" and item > 1 and len(raw) % item == 0 else 1
            payload = _zstd.compress(_shuffle(raw, shuf), self.level) if self.codec == "zstd" else raw
            h = _header({"codec": self.codec, "dtype": dtype, "frame": int(frame), "name": name, "part": p,
                         "parts": parts, "raw": len(raw), "row0": r0 if nrows else 0, "rows": n,
                         "shape": [int(s) for s in shape], "shuffle": shuf})
            self._put(_record(KIND_ARRAY, h, payload))

    def commit(self, frame: int) -> None:
        self._put(_record(KIND_COMMIT, _header({"frame": int(frame)}), b""))
        self._f.flush()
        os.fsync(self._f.fileno())

    def meta(self, json_text: str) -> None:
        self._put(_record(KIND_META, _header(json.loads(json_text)), b""))

    def close(self) -> None:
        if not self._f.closed:
            self._f.flush()
            self._f.close()


class PyCacheReader:
    """The pure-Python twin of orrunfx_core.CacheReader."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            found, keep = _scan(f)
        committed = {h["frame"] for k, h, _, _, _ in found if k == KIND_COMMIT}
        self._frames: dict[int, dict[str, dict]] = {}
        self._metas: list[str] = []
        for kind, h, at, plen, end in found:
            if end > keep:
                break
            if kind == KIND_META:
                self._metas.append(_header(h).decode())
            elif kind == KIND_ARRAY and h.get("frame") in committed:
                e = self._frames.setdefault(h["frame"], {}).setdefault(
                    h["name"], {"dtype": h["dtype"], "shape": h["shape"], "parts": []})
                if h["row0"] == 0:
                    e.update(dtype=h["dtype"], shape=h["shape"], parts=[])
                e["parts"].append((at, plen, h["codec"], h["raw"], h.get("shuffle", 1)))

    def frames(self) -> list[int]:
        return sorted(self._frames)

    def names(self, frame: int) -> list[str]:
        return sorted(self._frames.get(frame, {}))

    def metas(self) -> list[str]:
        return list(self._metas)

    def _entry(self, frame, name):
        try:
            return self._frames[frame][name]
        except KeyError:
            raise ValueError(f"no {name!r} in frame {frame} of {self.path}") from None

    def info(self, frame: int, name: str) -> tuple[str, list[int]]:
        e = self._entry(frame, name)
        return e["dtype"], list(e["shape"])

    def read(self, frame: int, name: str) -> np.ndarray:
        e = self._entry(frame, name)
        out = bytearray()
        with open(self.path, "rb") as f:
            for at, plen, codec, raw, shuf in e["parts"]:
                f.seek(at)
                b = f.read(plen)
                if codec == "zstd":
                    if _zstd is None:
                        raise OSError(f"{self.path} holds zstd data; install orrunfx-core or use Python 3.14+")
                    b = _unshuffle(_zstd.decompress(b), shuf)
                if len(b) != raw:
                    raise OSError(f"{self.path}: a part of {name!r} has the wrong size")
                out += b
        return np.frombuffer(out, dtype=np.uint8)


# -- one interface over both ------------------------------------------------------------------------------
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


def open_writer(path, codec: str = "zstd", level: int = 1, chunk_rows: int = CHUNK_ROWS,
                use_native: bool | None = None) -> Writer:
    """A writer on ``path`` (created, or continued after its last committed frame)."""
    if native.available() if use_native is None else use_native:
        return Writer(native._core.CacheWriter(str(path), codec, level, chunk_rows))
    return Writer(PyCacheWriter(path, codec, level, chunk_rows))


def open_reader(path, use_native: bool | None = None) -> Reader:
    """A reader of the committed frames in ``path``."""
    if native.available() if use_native is None else use_native:
        return Reader(native._core.CacheReader(str(path)))
    return Reader(PyCacheReader(path))
