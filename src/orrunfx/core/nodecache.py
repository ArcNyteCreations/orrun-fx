# SPDX-License-Identifier: GPL-3.0-or-later
"""The disk node cache: node results that survive a restart (docs/GRAPH_EVALUATOR.md "Disk cache").

A node's content key (``nodegraph._Run.key``: its type, version, parameters at the frame and its inputs' keys)
already says when two cooks give the same answer. This cache keeps the geometry a slow node cooked in a file
named by that key, so the next session, the ``orrunfx-graph`` command or another process gets it back instead of
cooking again.

* **Only the right nodes.** A node goes to disk when every output is geometry and its type is pure (the geometry
  nodes, Field to Mesh, or ``disk_cacheable(name)``): same key, same answer, no files or clocks read. Nodes that
  took less than ``min_seconds`` are not written (reading them back would cost about as much).
* **Never stale after a code change.** File names hash the node key together with a fingerprint of the code
  (every source file of orrunfx and splatchar, the compiled core, the numpy version): an update or a local edit
  starts a fresh set of files, and old ones age out.
* **Crash safe.** A file is written to a temporary name, synced and renamed, so it is whole or absent; a crash
  leaves at most a temporary file, removed on the next start. Every array carries a CRC32 (checked on read up to
  ``verify_bytes``; larger files are checked by size and header only, so a 50 GB value opens at once). A bad
  or unreadable file counts as a miss and is deleted. A full disk or any write error never fails a cook: the
  value is simply not kept.
* **Out of core.** Big arrays are memory-mapped read-only, not read: a huge cooked value costs no RAM until a
  node reads it, and the OS pages it out again under pressure. Values come back as copy-on-write geometry, so a
  node that changes one gets its own copy and the file is never written through.
* **Bounded.** ``budget_bytes`` (default 20 GB, ``ORRUNFX_NODE_CACHE_GB``) and a floor of free disk space;
  the least recently used files go first. Several processes can share one folder (renames are atomic; a file in
  use that cannot be deleted is skipped).

Writes go through one background thread so a cook never waits on the disk (``flush()`` waits). A value waits
``settle_seconds`` (1 s) first, and a newer value of the same node at the same frame replaces it, so dragging a
slider writes only where it stops. At exit, waiting values get a few seconds to be written. Nothing here
imports Qt or Warp.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import json
import mmap
import os
import shutil
import struct
import sys
import threading
import time
import weakref
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from ..folders import app_dir
from .geometry import CLASSES, GROUP_CLASSES, Geometry, _CowDict, _own

MAGIC = b"ORNC\x00\x01\r\n"  # format 1; the \r\n catches a file mangled by a text-mode copy
ROLES = ("vertex_point", "prim_start", "prim_closed", "attrib", "group")  # what write_file stores
_PREFIX = struct.Struct("<8sQI")  # magic, header length, header CRC32
ALIGN = 64
SUFFIX = ".onc"
DEFAULT_BUDGET_GB = 20.0
_DISK_TYPES: set[str] = {"field_to_mesh"}
_DISK_MODULES = {"orrunfx.core.geo_nodes"}
# node types whose cook reads only parameters and inputs, so their content key says all about their result;
# a node goes to disk only when every node upstream of it is one of these (an asset's definition or a plugin's
# code is not in the key, so a node fed by one is kept in memory only)
_KEYED_MODULES = {"orrunfx.core.geo_nodes", "orrunfx.core.field_nodes", "orrunfx.core.nodegraph"}


def disk_cacheable(type_name: str) -> None:
    """Let this node type's geometry go to the disk cache: its cook must depend only on its parameters and
    inputs (no files, clocks, global random state or scene objects read on the side)."""
    _DISK_TYPES.add(type_name)


def fully_keyed(t) -> bool:
    """A node type whose result depends only on its content key (parameters and inputs' keys)."""
    return t.name in _DISK_TYPES or getattr(t.cook, "__module__", None) in _KEYED_MODULES


def goes_to_disk(t) -> bool:
    """A node type whose results the disk cache keeps: pure, and every output is geometry."""
    if not t.outputs or any(o.type != "geometry" for o in t.outputs):
        return False
    return t.name in _DISK_TYPES or getattr(t.cook, "__module__", None) in _DISK_MODULES


# -- the code fingerprint ----------------------------------------------------------------------------
_salt: str | None = None
_salt_lock = threading.Lock()


def code_fingerprint() -> str:
    """A hash of everything that decides what a node cooks: the source of orrunfx and splatchar, the compiled
    core and numpy. Computed once per process (about 20 ms)."""
    global _salt
    with _salt_lock:
        if _salt is None:
            from . import native

            h = hashlib.sha1()
            h.update(f"{np.__version__}|native={native.available()}|{native.version()}".encode())
            for pkg in ("orrunfx", "splatchar"):
                spec = importlib.util.find_spec(pkg)
                if spec is None or not spec.submodule_search_locations:
                    h.update(f"{pkg}:absent".encode())
                    continue
                for loc in spec.submodule_search_locations:
                    files = sorted(Path(loc).rglob("*.py"))
                    if not files:  # a frozen app keeps no sources: its executable stands for them
                        exe = Path(sys.executable)
                        st = exe.stat()
                        h.update(f"{pkg}:frozen:{exe.name}:{st.st_size}:{st.st_mtime_ns}".encode())
                    for p in files:
                        h.update(str(p.relative_to(loc)).replace("\\", "/").encode())
                        h.update(p.read_bytes())
            lib = getattr(native._core, "__file__", None)
            if lib:  # the package __init__; the compiled library sits beside it
                for p in sorted(Path(lib).parent.glob("*")):
                    if p.suffix in (".so", ".pyd", ".dylib"):
                        h.update(p.read_bytes())
            _salt = h.hexdigest()
        return _salt


def _raw(a: np.ndarray) -> np.ndarray:
    """A contiguous array's bytes, without copying (zero-length arrays too)."""
    return a.reshape(-1).view(np.uint8)


# -- one file per value --------------------------------------------------------------------------------
def _pack(outputs: dict[str, Geometry]) -> tuple[bytes, list[np.ndarray]]:
    """The header and the arrays to write, in order."""
    arrays: list[np.ndarray] = []
    offset = 0
    head: dict = {"format": 1, "outputs": {}}

    def add(a: np.ndarray, **info) -> None:
        nonlocal offset
        if a.dtype == object:  # text: the distinct strings in the header, codes in the file
            values, codes = np.unique(a.astype(str), return_inverse=True)
            info["strings"] = [str(s) for s in values]
            a = codes.astype(np.int32 if len(values) < 2**31 else np.int64).reshape(a.shape)
        a = np.ascontiguousarray(a)
        offset = -(-offset // ALIGN) * ALIGN
        info.update(dtype=a.dtype.str, shape=list(a.shape), offset=offset, nbytes=int(a.nbytes),
                    crc=zlib.crc32(_raw(a)) if a.nbytes else 0)
        offset += a.nbytes
        arrays.append(a)
        items.append(info)

    todo = list(outputs.items())
    for name, geo in todo:  # the things it holds copies of follow it, under names no output can have
        for j, r in enumerate(geo.refs):
            todo.append((f"{name}\n{j}", r))
        items: list[dict] = []
        head["outputs"][name] = items
        add(geo.vertex_point, role="vertex_point")
        add(geo.prim_start, role="prim_start")
        add(geo.prim_closed, role="prim_closed")
        for cls in CLASSES:
            for k in geo.attribs[cls]:
                add(geo.read(cls, k), role="attrib", cls=cls, name=k)
        for cls in GROUP_CLASSES:
            for k in geo.groups[cls]:
                add(geo._read_group(cls, k), role="group", cls=cls, name=k)
    head["data_bytes"] = offset
    return json.dumps(head, separators=(",", ":")).encode(), arrays


def write_file(path: Path, outputs: dict[str, Geometry]) -> int:
    """Write ``outputs`` to ``path`` (temporary name, sync, rename). Returns the file's size."""
    head, arrays = _pack(outputs)
    start = -(-(_PREFIX.size + len(head)) // ALIGN) * ALIGN
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(_PREFIX.pack(MAGIC, len(head), zlib.crc32(head)))
            f.write(head)
            pos = _PREFIX.size + len(head)
            for a in arrays:
                pad = (-(pos - start)) % ALIGN
                if pad:
                    f.write(b"\0" * pad)
                    pos += pad
                f.write(_raw(a))
                pos += a.nbytes
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return pos


class BadFile(ValueError):
    """A cache file that is cut, damaged or of another format."""


def read_file(path: Path, verify_bytes: int = 64 << 20, mmap_bytes: int = 16 << 20) -> dict[str, Geometry]:
    """The geometry in a cache file. Arrays of ``mmap_bytes`` or more are memory-mapped (read-only); CRCs are
    checked when the file is at most ``verify_bytes``. Raises BadFile for a file that is not whole and right."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        pre = f.read(_PREFIX.size)
        if len(pre) < _PREFIX.size:
            raise BadFile("cut short")
        magic, hlen, hcrc = _PREFIX.unpack(pre)
        if magic != MAGIC or hlen > size:
            raise BadFile("not a node cache file")
        head_b = f.read(hlen)
        if len(head_b) != hlen or zlib.crc32(head_b) != hcrc:
            raise BadFile("header damaged")
        head = json.loads(head_b)
        start = -(-(_PREFIX.size + hlen) // ALIGN) * ALIGN
        if start + head["data_bytes"] > size:
            raise BadFile("cut short")
        verify = size <= verify_bytes
        big = any(i["nbytes"] >= mmap_bytes for items in head["outputs"].values() for i in items)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if big and size else None

        def load(i: dict) -> np.ndarray:
            # the header is checked for damage (CRC), not for honesty: sizes and names must agree with the file
            # before anything is allocated or set (review 2026-12-13, SEC-22)
            try:
                dt = np.dtype(i["dtype"])
                n = int(np.prod(i["shape"], dtype=np.int64))
                at, nbytes = start + int(i["offset"]), int(i["nbytes"])
            except (TypeError, ValueError, KeyError):
                raise BadFile("array header damaged") from None
            if dt.hasobject or n < 0 or nbytes != n * dt.itemsize or i["offset"] < 0 or at + nbytes > size:
                raise BadFile("array header does not match the file")
            if i.get("role") not in ROLES or (i["role"] in ("attrib", "group") and i.get("cls") not in
                                              (CLASSES if i["role"] == "attrib" else GROUP_CLASSES)):
                raise BadFile(f"unknown array role {i.get('role')!r}")
            if mm is not None and i["nbytes"] >= mmap_bytes:
                a = np.frombuffer(mm, dtype=dt, count=n, offset=at)  # read-only: the map is
                _remember(a, f"{path.name}@{at}")
            else:
                f.seek(at)
                buf = bytearray(i["nbytes"])
                if f.readinto(buf) != i["nbytes"]:
                    raise BadFile("cut short")
                a = np.frombuffer(buf, dtype=dt, count=n)
            if verify and i["nbytes"] and zlib.crc32(_raw(a)) != i["crc"]:
                raise BadFile(f"array {i.get('name', i['role'])!r} damaged")
            a = a.reshape(i["shape"])
            if "strings" in i:
                idx: np.ndarray[Any, np.dtype[Any]] = a
                if idx.size and (idx.dtype.kind not in "iu" or int(idx.min()) < 0 or int(idx.max()) >= len(i["strings"])):
                    raise BadFile("string indices out of range")
                names: np.ndarray[Any, np.dtype[Any]] = np.array(i["strings"], dtype=object)
                a = names[idx] if idx.size else np.empty(idx.shape, dtype=object)
            return a

        out = {}
        for name, items in head["outputs"].items():
            g = Geometry()
            attribs: dict = {c: {} for c in CLASSES}
            groups: dict = {c: {} for c in GROUP_CLASSES}
            for i in items:
                a = load(i)
                role = i["role"]
                if role == "attrib":
                    attribs[i["cls"]][i["name"]] = a
                elif role == "group":
                    groups[i["cls"]][i["name"]] = a
                else:
                    if a.flags.writeable:
                        a.flags.writeable = False
                    setattr(g, role, a)
            # copy-on-write, as if copied from the value on disk: a node that changes an array takes a copy
            g.attribs = {c: _CowDict(_own(d)) for c, d in attribs.items()}
            g.groups = {c: _CowDict(_own(d)) for c, d in groups.items()}
            out[name] = g
        for name in [k for k in out if "\n" in k]:  # copied things: each after what holds it, in order
            out[name.rpartition("\n")[0]].refs += (out[name],)
        return {k: g for k, g in out.items() if "\n" not in k}


# -- the cache ---------------------------------------------------------------------------------------
# -- content keys of mapped arrays ----------------------------------------------------------------------------
# A big array read from a cache file is named by that file (whose name is already a content key) and its offset,
# so a streamed LOD of it (core/stream.py) is found again after a restart without hashing gigabytes.
_mapped: dict[int, tuple[weakref.ref, str]] = {}
_mapped_lock = threading.Lock()


def _remember(a: np.ndarray, name: str) -> None:
    with _mapped_lock:
        for k in [k for k, (r, _) in _mapped.items() if r() is None]:
            del _mapped[k]
        _mapped[id(a)] = (weakref.ref(a), name)


def array_key(a: np.ndarray) -> str | None:
    """A content key of ``a`` when it is (a view of) an array mapped from a cache file, else None."""
    a = np.asarray(a)
    root = a
    while isinstance(root.base, np.ndarray):
        root = root.base
    with _mapped_lock:
        hit = _mapped.get(id(root))
    if hit is None or hit[0]() is not root:
        return None
    off = a.__array_interface__["data"][0] - root.__array_interface__["data"][0]
    return f"{hit[1]}+{off}:{a.shape}:{a.strides}:{a.dtype.str}"


def default_dir() -> Path:
    """``ORRUNFX_NODE_CACHE_DIR``, else the user's cache folder (never a synced folder)."""
    env = os.environ.get("ORRUNFX_NODE_CACHE_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return app_dir(base) / "nodes"


def enabled() -> bool:
    return os.environ.get("ORRUNFX_NODE_CACHE", "1").strip() not in ("0", "off", "false", "no")


class NodeCache:
    """Node results on disk, by content key. Thread safe; share one per folder in a process (``shared``)."""

    def __init__(self, root: str | Path | None = None, budget_bytes: int | None = None, min_seconds: float | None = None,
                 min_free_bytes: int = 2 << 30, verify_bytes: int = 64 << 20, mmap_bytes: int = 16 << 20,
                 background: bool = True, max_queued_bytes: int = 4 << 30, settle_seconds: float = 1.0):
        self.root = Path(root) if root is not None else default_dir()
        if budget_bytes is None:
            try:
                gb = float(os.environ.get("ORRUNFX_NODE_CACHE_GB", str(DEFAULT_BUDGET_GB)))
            except ValueError:
                gb = DEFAULT_BUDGET_GB
            budget_bytes = int(gb * (1 << 30))
        self.budget = max(0, int(budget_bytes))
        if min_seconds is None:  # ORRUNFX_NODE_CACHE_MIN_S=0 writes every pure geometry node (tests, farms)
            try:
                min_seconds = float(os.environ.get("ORRUNFX_NODE_CACHE_MIN_S", "0.05"))
            except ValueError:
                min_seconds = 0.05
        self.min_seconds, self.min_free = float(min_seconds), int(min_free_bytes)
        self.verify_bytes, self.mmap_bytes = int(verify_bytes), int(mmap_bytes)
        self.salt = code_fingerprint()
        self._lock = threading.RLock()
        self._index: dict[str, list] = {}  # file stem -> [size, last used]
        self._bytes = 0
        self.stats = {"hits": 0, "misses": 0, "writes": 0, "skipped": 0, "replaced": 0, "bad": 0, "errors": 0,
                      "evicted": 0}
        self.last_error: str | None = None
        self._queued = 0
        self._max_queued = int(max_queued_bytes)
        self._pending: set[str] = set()  # stems queued or being written
        self._jobs: dict = {}  # slot (node) -> [due time, stem, outputs, size]: one waiting value per node
        self._busy = 0  # jobs taken by the writer and not yet finished
        self._wake = threading.Condition(self._lock)
        self._background = background
        self.settle = max(0.0, float(settle_seconds))
        self.rescan_seconds = 10.0
        self._scanned = 0.0
        self._writer: threading.Thread | None = None
        self._scan()

    # -- the folder ------------------------------------------------------------------------------------
    def _scan(self) -> None:
        """Index the files there and remove temporary files a crash left (older than a minute: another process
        may be writing one right now)."""
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._error(e)
            return
        now = time.time()
        found: dict[str, list] = {}
        try:
            subs = [d.path for d in os.scandir(self.root) if d.is_dir()]
        except OSError as e:
            self._error(e)
            subs = []
        for sub in subs:
            try:
                entries = list(os.scandir(sub))
            except OSError:  # one unreadable folder: skip it, keep the rest
                continue
            for e in entries:
                try:
                    if e.name.endswith(".tmp"):
                        if now - e.stat().st_mtime > 60:
                            os.unlink(e.path)
                    elif e.name.endswith(SUFFIX):
                        st = e.stat()
                        found[e.name[:-len(SUFFIX)]] = [st.st_size, st.st_mtime]
                except OSError:
                    continue
        with self._lock:
            for stem, v in found.items():
                if stem not in self._index:
                    self._index[stem] = v
                    self._bytes += v[0]
            self._scanned = time.monotonic()

    def stem(self, key: str) -> str:
        return hashlib.sha1(f"{self.salt}|{key}".encode()).hexdigest()

    def _path(self, stem: str) -> Path:
        return self.root / stem[:2] / (stem + SUFFIX)

    def _error(self, e: BaseException) -> None:
        self.stats["errors"] += 1
        self.last_error = f"{type(e).__name__}: {e}"

    # -- reading -------------------------------------------------------------------------------------------
    def has(self, key: str) -> bool:
        """Whether a file for ``key`` is known. Files other processes wrote are picked up by a rescan of the
        folder at most every ``rescan_seconds`` (no file system call per node on the cook path)."""
        stem = self.stem(key)
        with self._lock:
            if stem in self._index or stem in self._pending:
                return stem in self._index
            stale = time.monotonic() - self._scanned > self.rescan_seconds
        if stale:
            self._scan()
            with self._lock:
                return stem in self._index
        return False

    def get(self, key: str) -> dict[str, Geometry] | None:
        """The outputs cooked for ``key``, or None (a damaged file is deleted and counts as a miss)."""
        stem = self.stem(key)
        path = self._path(stem)
        try:
            out = read_file(path, self.verify_bytes, self.mmap_bytes)
        except FileNotFoundError:
            with self._lock:
                self._forget(stem)
                self.stats["misses"] += 1
            return None
        except (BadFile, OSError, ValueError, KeyError, TypeError) as e:
            with self._lock:
                self.stats["bad"] += 1
                self.last_error = f"{path.name}: {e}"
                self._forget(stem)
            self._delete(path)
            return None
        now = time.time()
        try:
            os.utime(path, (now, now))  # least recently used goes first, in every process sharing the folder
        except OSError:
            pass
        with self._lock:
            self.stats["hits"] += 1
            if stem in self._index:
                self._index[stem][1] = now
            else:
                try:
                    size = path.stat().st_size
                    self._index[stem] = [size, now]
                    self._bytes += size
                except OSError:
                    pass
        return out

    # -- writing -------------------------------------------------------------------------------------------
    def put(self, key: str, outputs: dict, seconds: float = float("inf"), slot: str | None = None) -> bool:
        """Keep ``outputs`` (all Geometry) for ``key`` if the cook took ``min_seconds`` or more. False when
        skipped (too quick, too big for the budget, too much waiting, not geometry).

        With a background writer, a value waits ``settle_seconds`` before it is written, and a newer value for
        the same ``slot`` (the node) replaces one still waiting: dragging a slider writes only where it stops."""
        if seconds < self.min_seconds or not outputs or not all(isinstance(v, Geometry) for v in outputs.values()):
            return False
        size = sum(a.nbytes for g in outputs.values() for d in (*g.attribs.values(), *g.groups.values())
                   for a in dict.values(d)) + sum(g.vertex_point.nbytes + g.prim_start.nbytes for g in outputs.values())
        stem = self.stem(key)
        slot = stem if slot is None else slot
        with self._lock:
            if stem in self._index or stem in self._pending:
                return False
            old = self._jobs.get(slot)
            freed = old[3] if old is not None else 0
            if size > self.budget or self._queued - freed + size > self._max_queued:
                self.stats["skipped"] += 1
                return False
            if old is not None:  # replaced before it was written: never written
                self._pending.discard(old[1])
                self._queued -= old[3]
                self.stats["replaced"] += 1
            self._pending.add(stem)
            self._queued += size
            if self._background:
                self._jobs.pop(slot, None)  # re-insert: the dict stays in due order
                self._jobs[slot] = [time.monotonic() + self.settle, stem, outputs, size]
                if self._writer is None:
                    self._writer = threading.Thread(target=self._run, name="orrunfx-nodecache", daemon=True)
                    self._writer.start()
                    _live.add(self)
                self._wake.notify_all()
                return True
        self._write(stem, outputs, size)
        return True

    def _run(self) -> None:
        while True:
            with self._lock:
                while True:
                    if self._jobs:
                        slot, job = next(iter(self._jobs.items()))
                        wait = job[0] - time.monotonic()
                        if wait <= 0 or job[0] == float("-inf"):
                            del self._jobs[slot]
                            self._busy += 1
                            break
                        self._wake.wait(wait)
                    else:
                        self._wake.wait()
            try:
                self._write(*job[1:])
            finally:
                with self._lock:
                    self._busy -= 1
                    self._wake.notify_all()

    def _write(self, stem: str, outputs: dict, size: int) -> None:
        path = self._path(stem)
        try:
            self._make_room(size)
            free = shutil.disk_usage(self.root).free
            if free - size < self.min_free:
                with self._lock:
                    self.stats["skipped"] += 1
                    self.last_error = f"not written: {free >> 20} MB free on the cache disk"
                return
            path.parent.mkdir(parents=True, exist_ok=True)  # the folder may have been deleted meanwhile
            n = write_file(path, outputs)
            with self._lock:
                self._forget(stem)  # another process may have written it first: count it once
                self._index[stem] = [n, time.time()]
                self._bytes += n
                self.stats["writes"] += 1
        except Exception as e:  # noqa: BLE001  (a cache write never fails a cook: the value is just not kept)
            with self._lock:
                self._error(e)
        finally:
            with self._lock:
                self._pending.discard(stem)
                self._queued -= size

    def flush(self, timeout: float | None = None) -> bool:
        """Write every waiting value now and wait until all are on disk (or ``timeout`` seconds). True when done."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            for job in self._jobs.values():
                job[0] = float("-inf")
            self._wake.notify_all()
            while self._jobs or self._busy:
                left = 0.5 if end is None else min(0.5, end - time.monotonic())
                if left <= 0:
                    return False
                self._wake.wait(left)
        return True

    # -- room ------------------------------------------------------------------------------------------
    def _forget(self, stem: str) -> None:
        got = self._index.pop(stem, None)
        if got is not None:
            self._bytes -= got[0]

    def _delete(self, path: Path) -> bool:
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:  # open in another process (Windows): try again another time
            return False

    def _make_room(self, size: int) -> None:
        with self._lock:
            if self._bytes + size <= self.budget:
                return
            order = sorted(self._index.items(), key=lambda kv: kv[1][1])
        for stem, _ in order:
            with self._lock:
                if self._bytes + size <= self.budget:
                    return
            if self._delete(self._path(stem)):
                with self._lock:
                    self._forget(stem)
                    self.stats["evicted"] += 1

    def clear(self) -> int:
        """Delete every cache file in the folder, from any process (files in use are skipped). Returns the
        number deleted."""
        self.flush()
        self._scan()
        n = 0
        with self._lock:
            stems = list(self._index)
        for stem in stems:
            if self._delete(self._path(stem)):
                with self._lock:
                    self._forget(stem)
                n += 1
        return n

    def info(self) -> dict:
        with self._lock:
            return {"folder": str(self.root), "files": len(self._index), "bytes": self._bytes,
                    "budget_bytes": self.budget, "min_seconds": self.min_seconds, "queued": len(self._pending),
                    **self.stats, "last_error": self.last_error}


_shared: dict[str, NodeCache] = {}
_shared_lock = threading.Lock()


def shared(root: str | Path | None = None) -> NodeCache | None:
    """The process's cache for ``root`` (default folder when None), or None when ``ORRUNFX_NODE_CACHE=0``."""
    if not enabled():
        return None
    path = str(Path(root) if root is not None else default_dir())
    with _shared_lock:
        c = _shared.get(path)
        if c is None:
            c = _shared[path] = NodeCache(path)
        return c


_live: weakref.WeakSet = weakref.WeakSet()  # caches with a writer thread


@atexit.register
def _flush_at_exit() -> None:
    """At exit: write what is still waiting (a few seconds at most; the rest is cooked again next time)."""
    for c in list(_live):
        c.flush(timeout=5.0)
