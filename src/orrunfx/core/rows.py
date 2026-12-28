# SPDX-License-Identifier: GPL-3.0-or-later
"""Row spans: one node's work on huge geometry, split across threads (docs/GRAPH_EVALUATOR.md "Row spans").

The graph evaluator runs independent *branches* side by side; this module splits the work *inside* one node.
A point-wise job (each output row depends only on the same input row) is cut into spans of whole chunks
(``SPAN`` rows, a multiple of ``chunks.CHUNK``, so spans line up with ChunkTable chunks) and the spans run on a
thread pool. numpy and the Rust core release the GIL on arrays this size, so the spans really run at once.

* **The same answer, bit for bit.** Every span writes only its own rows of a preallocated output, with the
  same arithmetic as the one-piece code, so the result does not depend on the thread count (the parity tests
  compare one piece, spans on one thread and spans on several).
* **Small temporaries.** numpy's temporaries are one span long (a few MB), not one geometry long: hashing
  10M points used to make six 240 MB temporaries at once.
* **Ready for out-of-core.** A span is the unit a streaming store (chunks.ChunkedArray) can page in and out.
* **No deadlock.** Spans never start spans: a ``run`` called from a span worker runs inline. The row pool is
  separate from the evaluator's branch pool, so a branch waiting on its spans never blocks a branch slot.
* **Errors.** When spans fail, spans not started yet are cancelled, every running span is waited for, and the
  error of the first failing span (in row order) is raised. An in-place job may then be partly written; the
  callers' outputs are new arrays except ``fill``/``unit_rows`` on a node's own copy, which the failed cook drops.

Small jobs (under ``MIN_ROWS``) run inline in one piece: a thread hand-off costs more than it saves there.
With one worker (or inside a span worker) big jobs still go span by span, on the calling thread.
Nothing here imports Qt or Warp.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor

import numpy as np

from . import spill

CHUNK = 1 << 16  # same as chunks.CHUNK (not imported: chunks imports Warp)
SPAN = 4 * CHUNK  # 262,144 rows per task: ~6 MB of float64 xyz, big enough that numpy drops the GIL
MIN_ROWS = 2 * SPAN  # below this a job runs on the calling thread

_pool: ThreadPoolExecutor | None = None
_pool_size = 0
_pool_lock = threading.Lock()
_local = threading.local()


def workers() -> int:
    """``ORRUNFX_ROW_WORKERS`` (1 = the calling thread only, still span by span), else one per CPU this process
    may use, at most 32."""
    env = os.environ.get("ORRUNFX_ROW_WORKERS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    try:
        cpus = len(os.sched_getaffinity(0))  # respects container / affinity limits (Linux)
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(1, min(32, cpus))


def _get_pool(n: int) -> ThreadPoolExecutor:
    global _pool, _pool_size
    with _pool_lock:
        if _pool is None or _pool_size != n:
            # a new size gets a new pool; the old one is left running (another node may still be submitting
            # to it) and is collected once nothing holds it
            _pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="orrunfx-rows",
                                       initializer=lambda: setattr(_local, "worker", True))
            _pool_size = n
        return _pool


def spans(n: int, span: int | None = None) -> list[tuple[int, int]]:
    """``[(start, stop), ...]`` covering ``range(n)`` in order, each ``span`` (default SPAN) rows but the last."""
    span = max(1, int(SPAN if span is None else span))
    return [(s, min(s + span, n)) for s in range(0, max(0, int(n)), span)]


def parallel(n: int) -> bool:
    """True when a job of ``n`` rows would be split across threads."""
    return n >= MIN_ROWS and workers() > 1 and not getattr(_local, "worker", False)


def run(fn: Callable[[int, int], None], n: int, span: int | None = None) -> None:
    """Call ``fn(start, stop)`` for every span of ``range(n)``, on the row pool when it is worth it.

    ``fn`` must write only rows ``start:stop`` of its outputs and must not change shared state otherwise."""
    if not parallel(n):
        for s, e in (spans(n, span) if n >= MIN_ROWS else [(0, n)] if n > 0 else []):
            fn(s, e)  # one thread, still span by span: temporaries stay one span long
        return
    pool = _get_pool(workers())  # once per job: the same pool for every span
    futs = []
    first: BaseException | None = None
    try:
        for s, e in spans(n, span):
            futs.append(pool.submit(fn, s, e))
    except BaseException as e:  # noqa: BLE001 - submit failed (shutdown): wait for what was queued, re-raise
        first = e
    for f in futs:  # no span may still be writing when we return; raise the first failure in row order
        try:
            f.result()
        except CancelledError:
            pass
        except BaseException as e:  # noqa: BLE001 - re-raised below
            if first is None:
                first = e
                for g in futs:
                    g.cancel()  # spans not started yet are skipped
    if first is not None:
        raise first


def each(a: np.ndarray, n: int) -> np.ndarray:
    """``np.repeat(a, n, 0)``, which holds Python's lock from beginning to end: with several threads at it the app's window
    waits for all of them. This copies without it."""
    a = np.asarray(a)
    return np.broadcast_to(a[:, None], (len(a), n, *a.shape[1:])).reshape(-1, *a.shape[1:])


def distinct(a: np.ndarray) -> np.ndarray:
    """``np.unique(a)`` of whole numbers, also without Python's lock (numpy keeps it for its hash table)."""
    a = np.sort(a, axis=None)
    return a[np.concatenate([[True], a[1:] != a[:-1]])] if len(a) else a


def compress(a: np.ndarray, keep: np.ndarray, offsets: np.ndarray | None = None) -> np.ndarray:
    """``a[keep]`` for a boolean ``keep``, filled span by span. ``offsets`` (from ``keep_offsets``) can be
    shared by many arrays with the same ``keep``."""
    n = len(keep)
    if not parallel(n) or a.dtype == object:  # Python objects: the copy holds the GIL anyway
        return a[keep]
    if offsets is None:
        offsets = keep_offsets(keep)
    out = spill.empty((int(offsets[-1]), *a.shape[1:]), dtype=a.dtype)

    def part(s: int, e: int) -> None:
        for s0, e0 in spans(e - s):  # run() always hands over SPAN-aligned ranges; split them into SPAN rows
            i = (s + s0) // SPAN
            out[offsets[i]:offsets[i + 1]] = a[s + s0:s + e0][keep[s + s0:s + e0]]

    run(part, n)
    return out


def keep_offsets(keep: np.ndarray) -> np.ndarray:
    """Where each span's kept rows start in ``a[keep]`` (one more entry: the total)."""
    parts = spans(len(keep))
    counts = np.zeros(len(parts) + 1, dtype=np.int64)

    def count(s: int, e: int) -> None:
        for s0, e0 in spans(e - s):
            counts[(s + s0) // SPAN + 1] = np.count_nonzero(keep[s + s0:s + e0])

    run(count, len(keep))
    return np.cumsum(counts)


def fill(a: np.ndarray, mask: np.ndarray, value) -> None:
    """``a[mask] = value`` span by span (``value`` is one value, broadcast to every masked row)."""
    run(lambda s, e: a[s:e].__setitem__(mask[s:e], value), len(mask))
