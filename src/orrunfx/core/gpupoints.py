# SPDX-License-Identifier: GPL-3.0-or-later
"""Point attributes that stay on the GPU between nodes (docs/EFFECTS.md "How point nodes run").

A node made of point code (``core/pointprog.py``) calls :func:`apply`. With a graphics card and enough points nothing runs
yet: the geometry gets :class:`Column` attributes that remember the code. The next such node adds its code to it, so a chain
of nodes becomes one kernel, run when something needs a value. A column read as an array is fetched then, once. Without a
graphics card, or if anything goes wrong on it, the same code runs in NumPy at once.
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from . import pointprog as PP

log = logging.getLogger(__name__)
MIN_POINTS = 2_000  # fewer run faster in NumPy than a trip to the card
MAX_STEPS = 40  # code of this many nodes at most goes into one kernel
_BIG = 2**31 - 1
_LOCK = threading.RLock()
_gpu: Any = None  # simkit.points.PointGpu, False when there is none
_HOST = {"f": np.float32, "i": np.int32, "b": np.uint32}
_ARRAY = {"f": np.float64, "i": np.int64, "b": bool}
MAX_FAILS = 3  # GPU failures before point code stays in NumPy
_fails = 0
STATS = {"kernels": 0, "steps": 0, "uploads": 0, "fetches": 0, "moved": 0, "waits": 0}


def gpu():
    """The point kernels' device, or None. ``ORRUNFX_POINTS``: ``cpu`` never, ``gpu`` also a software Vulkan (tests)."""
    global _gpu
    want = os.environ.get("ORRUNFX_POINTS", "auto")
    if want == "cpu" or _fails >= MAX_FAILS:
        return None
    with _LOCK:
        if _gpu is None:
            _gpu = False
            try:
                from . import vulkan_backend

                b = vulkan_backend.pick()
                if b.kind == "vulkan" or (want == "gpu" and b.usable):
                    from ..simkit.device import sim_device
                    from ..simkit.points import PointGpu

                    _gpu = PointGpu(sim_device())
            except Exception as e:  # noqa: BLE001 - no card, no driver, no slangpy: NumPy runs the same code
                log.info("point nodes run on the CPU: %s", e)
        return _gpu or None


def _failed(e: BaseException) -> None:
    """This program runs in NumPy instead. After a few of these nothing new goes to the card (what is on it can still be
    read back)."""
    global _fails
    _fails += 1
    log.warning("point code ran in NumPy, the GPU failed: %s", e)


class Column:
    """One attribute (or group) of every point: on the GPU, in memory, or still to be worked out by a :class:`Job`."""

    __slots__ = ("n", "size", "kind", "_buf", "_host", "_array", "_job", "__weakref__")

    def __init__(self, n: int, size: int, kind: str, buf=None, host=None, job=None):
        self.n, self.size, self.kind = n, size, kind
        self._buf, self._host, self._array, self._job = buf, host, None, job
        if buf is not None:
            _keep_in_budget(self)

    @classmethod
    def of(cls, a: np.ndarray) -> Column | None:
        """A column of an attribute array, or None for what a kernel can't hold (text, numbers past 32 bits)."""
        if a.dtype == object or a.ndim > 2:
            return None
        kind = "b" if a.dtype == bool else "i" if a.dtype.kind in "iu" else "f"
        if kind == "i" and len(a) and max(abs(int(a.max())), abs(int(a.min()))) > _BIG:
            return None
        return cls(len(a), 1 if a.ndim == 1 else a.shape[1], kind, host=np.ascontiguousarray(a, _HOST[kind]))

    @property
    def nbytes(self) -> int:
        return 4 * self.n * self.size

    @property
    def shape(self) -> tuple:
        return (self.n,) if self.size == 1 else (self.n, self.size)

    def __len__(self) -> int:
        return self.n

    def array(self) -> np.ndarray:
        """The values as geometry holds them (float64, int64 or bool); read-only, shared."""
        with _LOCK:
            if self._array is None:
                a = self.host().reshape(self.shape).astype(_ARRAY[self.kind])
                if self.kind == "f" and not np.isfinite(a).all():
                    from .geometry import GeometryError

                    raise GeometryError("the point code gave a value that is not a number or is infinite")
                a.flags.writeable = False
                self._array = a
                self._host = None if self._buf is not None else self._host
            return self._array

    def host(self) -> np.ndarray:
        with _LOCK:
            if self._job is not None:
                self._job.run()
            if self._host is None:
                if self._array is not None:
                    return np.ascontiguousarray(self._array, _HOST[self.kind])
                STATS["fetches"] += 1
                try:
                    self._host = _gpu.fetch(self._buf, self.n * self.size, _HOST[self.kind]) if self.n else np.zeros(0, _HOST[self.kind])
                except Exception as e:
                    from .geometry import GeometryError

                    raise GeometryError(f"the graphics card lost these points ({e}); change a setting to cook them again") from e
            return self._host

    def buffer(self):
        """On the GPU (call under ``_LOCK``, with a GPU)."""
        if self._job is not None:
            self._job.run()
        if self._buf is None:
            STATS["uploads"] += 1
            self._buf = _gpu.upload(self.host())
            _keep_in_budget(self)
        return self._buf

    def rows(self):
        """The buffer, or the values where they are not on the GPU yet."""
        if self._job is not None:
            self._job.run()
        if self._buf is not None:
            return self._buf
        STATS["uploads"] += 1
        return self.host()

    def __getitem__(self, i):
        return self.array()[i]

    def copy(self) -> np.ndarray:
        return self.array().copy()

    def __reduce__(self):  # saved and sent to other processes as its values
        return (np.array, (self.array(),))


_on_gpu: OrderedDict[int, weakref.ref] = OrderedDict()
_held = 0  # bytes on the card at most: what was there at the last count, and all that came since


def _budget() -> int:
    """Bytes of the card that points may hold: ``ORRUNFX_POINTS_MB``, else a quarter of its memory, 1 to 4 GB."""
    mb = os.environ.get("ORRUNFX_POINTS_MB")
    return int(mb) << 20 if mb else min(max(_gpu.memory // 4, 1 << 30), 4 << 30)


def _headroom(budget: int) -> int:
    """How far below the budget the oldest frames start to move, so that the next frames find room."""
    return min(budget // 4, 512 << 20)


def _keep_in_budget(new: Column) -> None:
    """Frames of a simulation are kept: past ``ORRUNFX_POINTS_MB`` the oldest columns move to memory. A thread of its own
    moves them, ahead of time; only when it can't keep up does a new column wait for it."""
    global _held, _moving
    _on_gpu[id(new)] = weakref.ref(new)
    _held += new.nbytes
    budget = _budget()
    start = budget - _headroom(budget)
    if _held <= start:
        return
    _land()
    live, total = [], 0
    for k, r in list(_on_gpu.items()):
        c = r()
        if c is None or c._buf is None:
            del _on_gpu[k]
        else:
            live.append((k, c))
            total += c.nbytes
    batch, size = [], 0
    for k, c in live:
        if total <= start - budget // 32 or c is new:
            break
        del _on_gpu[k]
        total -= c.nbytes
        if c._array is not None or c._host is not None or not c.n:  # (in memory already)
            if c._array is None and c._host is None:
                c._host = np.zeros(0, _HOST[c.kind])
            c._buf = None
            continue
        batch.append(c)
        size += c.nbytes
        if size >= _BATCH:
            _move(batch, size)
            batch, size = [], 0
    if batch:
        _move(batch, size)
    _held = total
    while _held + _moving > budget and _moves:
        STATS["waits"] += 1
        _land(wait=True)


_BATCH = 32 << 20  # bytes that move together
_moves: deque = deque()  # (future, [(column, its buffer, its kind)], bytes), oldest first
_moving = 0  # bytes in there
_mover: ThreadPoolExecutor | None = None


def _move(cols: list, size: int) -> None:
    global _mover, _moving
    if _mover is None:
        _mover = ThreadPoolExecutor(1, thread_name_prefix="points-off-card")
    # (the columns weakly: what nobody needs any more need not be kept; the buffers stay until they are read)
    rows = [(weakref.ref(c), c._buf) for c in cols]
    _moves.append((_mover.submit(_gpu.move_out, [(c._buf, c.n * c.size, _HOST[c.kind]) for c in cols]), rows, size))
    _moving += size
    STATS["moved"] += len(cols)


def _land(wait: bool = False) -> None:
    """Takes over what has arrived in memory (under ``_LOCK``); ``wait``: at least the oldest batch."""
    global _held, _moving
    while _moves and (wait or _moves[0][0].done()):
        done, rows, size = _moves.popleft()
        wait = False
        _moving -= size
        try:
            got = done.result()
        except Exception as e:  # noqa: BLE001 - they stay on the card, and are tried again with later ones
            log.warning("points could not move off the graphics card: %s", e)
            for r, _b in rows:
                c = r()
                if c is not None and c._buf is not None:
                    _on_gpu[id(c)] = r
                    _held += c.nbytes
            continue
        for (r, b), a in zip(rows, got, strict=True):
            c = r()
            if c is not None and c._buf is b:
                if c._array is None and c._host is None:
                    c._host = a
                c._buf = None


class Job:
    """Point code not run yet: ``steps`` over ``inputs`` (name: Column) that will fill ``outs``."""

    def __init__(self, n: int, inputs: dict, steps: list, outs: dict):
        self.n, self.inputs, self.steps, self.outs = n, inputs, steps, outs
        self.done = False

    def _finish(self) -> None:
        self.done = True
        self.steps, self.inputs, self.outs = [], {}, {}  # (they hold columns)

    def run(self) -> None:
        with _LOCK:
            if self.done:
                return
            try:
                if _gpu and _fails < MAX_FAILS:
                    ins = {k: (c.buffer(), c.size, c.kind) for k, c in self.inputs.items()}
                    outs = {k: (_gpu.blank(self.n * c.size), c.size, c.kind) for k, c in self.outs.items()}
                    _gpu.program(self.n, self.steps, ins, outs, self.n)
                    STATS["kernels"] += 1
                    STATS["steps"] += len(self.steps)
                    for k, c in self.outs.items():
                        c._buf, c._job = outs[k][0], None
                        _keep_in_budget(c)
                    return
            except Exception as e:  # noqa: BLE001 - the same code runs in NumPy
                _failed(e)
            finally:
                if all(c._job is None for c in self.outs.values()):
                    self._finish()
            env = {k: c.host().reshape(c.shape) for k, c in self.inputs.items()}
            ints = _ints(self.inputs, self.outs)
            for t, params, glob, mask in self.steps:
                got = run_host(t, self.n, env, params, glob, None if mask is None else env[mask] != 0)
                env.update({k: np.floor(v + 0.5) if k in ints else v for k, v in got.items()})
            for k, c in self.outs.items():
                c._host = _cast(env[k], c.kind).reshape(-1) if c.size == 1 else _cast(env[k], c.kind)
                c._job = None
            self._finish()


def _ints(inputs: dict, outs: dict) -> set:
    """Whole-number attributes: they are rounded after every step, not only when stored."""
    return {k for cols in (inputs, outs) for k, c in cols.items() if c.kind == "i"}


def _cast(a: np.ndarray, kind: str) -> np.ndarray:
    return np.floor(a + 0.5).astype(np.int32) if kind == "i" else (a != 0).astype(np.uint32) if kind == "b" else np.ascontiguousarray(a, np.float32)


def run_host(t: PP.Typed, n: int, env: dict, params: dict, glob: dict, mask) -> dict:
    A = {}
    for k, s in {**t.writes, **t.reads}.items():
        if k in env:
            A[k] = env[k]
        elif k in t.reads or mask is not None:
            A[k] = np.full((n, s) if s > 1 else n, 0.8 if k in PP.WHITE and k in t.reads else 0.0, np.float32)
    return PP.run_numpy(t, n, A, params, {**glob, "count": n}, mask)


# -- what nodes call -------------------------------------------------------------------------------------------
def raw(g, name: str, cls: str = "point"):
    """An attribute as it is stored: an array or a Column."""
    return dict.get(g.attribs[cls], name)


def size_of(a) -> int:
    return a.size if isinstance(a, Column) else 1 if a.ndim == 1 else a.shape[1]


def apply(g, code: str, ctx=None, mask=None, **params):
    """A copy of ``g`` with point code run on it. ``mask``: a boolean array, or the name of a point group, to change only
    those points; ``params``: what ``$name`` stands for."""
    n = g.count("point")
    out = g.copy()
    A = out.attribs["point"]
    params = {k: np.asarray(v, np.float64) for k, v in params.items()}
    attrs = {k: size_of(a) for k, a in dict.items(A) if getattr(a, "dtype", None) != object}
    p = PP.parse(code)
    text = [k for k in (*p.reads, *p.writes) if k in A and k not in attrs]
    if text:
        raise PP.ProgramError(f"@{text[0]} holds text; point code works with numbers")
    try:
        t = PP.lower(p, attrs, {k: int(v.size) for k, v in params.items()})
    except PP.ProgramError:
        if n:
            raise
        return out  # no points yet, so not their attributes either (a source before its first particle)
    return _applied(g, out, t, params, ctx, mask)


def apply_typed(g, t: PP.Typed, params: dict, ctx=None, mask=None):
    """:func:`apply` for a program that is ready (``core/values.py`` writes them)."""
    return _applied(g, g.copy(), t, {k: np.asarray(v, np.float64) for k, v in params.items()}, ctx, mask)


def _applied(g, out, t: PP.Typed, params: dict, ctx, mask):
    from .geometry import GeometryError

    n, A = g.count("point"), out.attribs["point"]
    glob = {"time": float(getattr(ctx, "time", 0.0)), "frame": float(getattr(ctx, "frame", 0.0)), "dt": float(getattr(ctx, "step", 0.0))}
    if not n or not t.writes:
        for k, s in t.writes.items():
            if k not in A:
                A[k] = np.zeros((n, s) if s > 1 else n)
        return out
    if isinstance(mask, str):
        mask = dict.get(out.groups["point"], mask)
        if mask is None:
            raise GeometryError("no such point group")
    ints = {k for k in t.writes if k in A and _is_int(dict.get(A, k))}
    if n >= MIN_POINTS and gpu() is not None:
        with _LOCK:
            cols = _lazy(out, n, t, params, glob, mask, ints)
        if cols is not None:
            for k, c in cols.items():
                A[k] = c
            return out
    env = {k: g.read("point", k) for k in {**t.reads, **t.writes} if k in A}
    m = mask.array() if isinstance(mask, Column) else mask
    for k, v in run_host(t, n, env, params, glob, m).items():
        if not np.isfinite(v).all():
            raise GeometryError(f"the point code gave @{k} a value that is not a number or is infinite")
        A[k] = np.floor(v + 0.5).astype(np.int64) if k in ints else v.astype(np.float64)
    return out


def _is_int(a) -> bool:
    return a.kind == "i" if isinstance(a, Column) else a.dtype.kind in "iu"


def _column(a) -> Column | None:
    return a if isinstance(a, Column) else Column.of(a)


def _changed(job: Job, now: dict, t: PP.Typed) -> bool:
    """Whether an attribute that ``t`` uses is not what it is inside ``job``'s kernel: set, replaced or deleted in between."""
    read = {k for s in job.steps for k in s[0].reads}
    written = {k for s in job.steps for k in s[0].writes}
    for k in {**t.reads, **t.writes}:
        a = now.get(k)
        if k in written:
            if k not in job.outs or a is not job.outs[k]:
                return True
        elif k in job.inputs:
            if a is not job.inputs[k]:
                return True
        elif k in read and (a is not None or k in PP.WHITE):  # an earlier step saw its default
            return True
    return False


def _lazy(g, n, t, params, glob, mask, ints) -> dict | None:
    A = g.attribs["point"]
    now = {k: a for k, a in dict.items(A)}
    jobs = {id(a._job): a._job for a in now.values() if isinstance(a, Column) and a._job is not None}
    job = next(iter(jobs.values())) if len(jobs) == 1 else None
    fresh_all = PP.replaced(t) if mask is None else set()  # their old values need not go to the card
    need = [k for k in {**t.reads, **t.writes} if k in now and k not in fresh_all]
    if job is not None and (len(job.steps) >= MAX_STEPS or _changed(job, now, t)):
        job = None  # what is pending runs first, in a kernel of its own
    inputs = dict(job.inputs) if job else {}
    steps = list(job.steps) if job else []
    outs = {k: c for k, c in job.outs.items() if now.get(k) is c} if job else {}
    for k in need:
        if k in outs or k in inputs:
            continue
        c = _column(now[k])
        if c is None:
            return None
        inputs[k] = c
        if c is not now[k]:
            A[k] = c  # uploaded once, whatever reads it next
    name = None
    if mask is not None:
        c = _column(mask)
        name = next((k for k, v in inputs.items() if v is c), None) or f"m_{len(inputs)}"
        inputs[name] = c
    fresh = {k: Column(n, s, "i" if k in ints else "f") for k, s in t.writes.items()}
    keep = {k: Column(n, c.size, c.kind) for k, c in outs.items() if k not in fresh}
    new = Job(n, inputs, [*steps, (t, params, glob, name)], {**keep, **fresh})
    for c in new.outs.values():
        c._job = new
    return new.outs


def kill(g, code: str, ctx=None, mask=None, **params):
    """``g`` without the points for which ``code`` sets ``@dead_`` to something else than 0. Points only on the GPU; with
    faces or text attributes the NumPy way."""
    g2 = apply(g, code, ctx, mask, **params)
    A = g2.attribs["point"]
    dead = dict.get(A, "dead_")
    n = g.count("point")
    del A["dead_"]
    if isinstance(dead, Column) and not g2.count("prim"):
        with _LOCK:
            cols = {("a", k): _column(a) for k, a in dict.items(A)} | {("g", k): _column(a) for k, a in dict.items(g2.groups["point"])}
            if gpu() is not None and all(c is not None for c in cols.values()):
                try:
                    return _kill_gpu(g2, n, dead, cols)
                except Exception as e:  # noqa: BLE001 - the same in NumPy
                    _failed(e)
    d = np.asarray(dead.array() if isinstance(dead, Column) else dead) != 0
    return g2.delete("point", d) if d.any() else g2


def _kill_gpu(g, n: int, dead: Column, cols: dict):
    flag = PP.lower(PP.parse("@f_ = @dead_ == 0"), {"dead_": 1}, {})
    keep = Column(n, 1, "b")
    job = dead._job
    if job is not None:  # with what is pending, in one kernel
        outs = {k: c for k, c in job.outs.items() if any(c is x for x in cols.values())}
        merged = Job(n, job.inputs, [*job.steps, (flag, {}, {"time": 0, "frame": 0, "dt": 0}, None)], {**outs, "f_": keep})
        for c in merged.outs.values():
            c._job = merged
    else:
        keep._job = Job(n, {"dead_": dead}, [(flag, {}, {"time": 0, "frame": 0, "dt": 0}, None)], {"f_": keep})
    bufs = [(c.buffer(), c.size) for c in (keep, *cols.values())]
    left, new = _gpu.keep(n, bufs[0][0], bufs[1:])
    if left == n:
        for (where, k), c in cols.items():
            (g.attribs if where == "a" else g.groups)["point"][k] = c
        return g
    out = g.copy()
    for ((where, k), c), b in zip(cols.items(), new, strict=True):
        d = (out.attribs if where == "a" else out.groups)["point"]
        d[k] = Column(left, c.size, c.kind, buf=b)
    return out


def join(g, new):
    """``new``'s points after ``g``'s, or None when that isn't a job for the GPU (``Geometry.merge`` then)."""
    na, nb = g.count("point"), new.count("point")
    if na + nb < MIN_POINTS or not na or not nb or g.count("prim") or new.count("prim") or gpu() is None:
        return None
    out = g.copy()
    with _LOCK:
        plan = []
        for where in ("attribs", "groups"):
            a, b = getattr(g, where)["point"], getattr(new, where)["point"]
            for k in {**dict.fromkeys(a), **dict.fromkeys(b)}:
                ca, cb = (_column(dict.get(d, k)) if k in d else None for d in (a, b))
                if (k in a and ca is None) or (k in b and cb is None):
                    return None
                if ca is None and cb is not None:
                    ca = Column(na, cb.size, cb.kind, host=np.zeros(na * cb.size, _HOST[cb.kind]))
                if cb is None and ca is not None:
                    cb = Column(nb, ca.size, ca.kind, host=np.zeros(nb * ca.size, _HOST[ca.kind]))
                assert ca is not None and cb is not None  # (one of them has it)
                if (ca.size, ca.kind) != (cb.size, cb.kind):
                    return None
                plan.append((where, k, ca, cb))
        try:
            bufs = _gpu.join(na, nb, [(ca.buffer(), cb.rows(), ca.size) for _w, _k, ca, cb in plan])
            for (where, k, ca, _cb), buf in zip(plan, bufs, strict=True):
                getattr(out, where)["point"][k] = Column(na + nb, ca.size, ca.kind, buf=buf)
        except Exception as e:  # noqa: BLE001 - Geometry.merge does the same
            _failed(e)
            return None
    for k, a in dict.items(new.attribs["detail"]):
        if k not in out.attribs["detail"]:
            out.attribs["detail"][k] = a
    return out
