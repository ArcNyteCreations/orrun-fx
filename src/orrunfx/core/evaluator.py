# SPDX-License-Identifier: GPL-3.0-or-later
"""The parallel, headless node graph evaluator (docs/GRAPH_EVALUATOR.md).

``Graph.cook`` and ``Graph.evaluate`` run through here. It cooks the same nodes, with the same keys and the same
results as the serial walk in ``nodegraph._Run``, but:

* **Independent branches cook at the same time.** Geometry nodes spend their time in numpy and the Rust core,
  which release the GIL, so branches that do not feed each other run on a thread pool.
* **No recursion.** Keys and the cook plan are built with explicit stacks, so a chain of 100k nodes cooks
  (the serial walk stopped near Python's recursion limit, ~1000 nodes deep).
* **The same answer every time.** ``cooked``/``reused`` come out in the serial order, and when nodes fail the
  error raised is the one the serial walk would raise (the first failing node in its order).
* **Cancel, progress and timings.** A ``cancel`` event stops between nodes; ``on_node`` hears each node finish;
  ``timings`` holds seconds per node, for ``profile_graph`` and the ``orrunfx-graph`` command.
* **Memory for huge graphs.** ``retain="targets"`` frees a node's value once everything that reads it has
  cooked, so a long chain over billions of points holds a few values at a time, not one per node.
* **Results that outlive the process.** With ``disk=`` (a ``nodecache.NodeCache``), a node the memory cache
  misses is looked up on disk before it is planned to cook, and slow pure geometry nodes are written there
  after they cook, so a restart, another process or ``orrunfx-graph`` reuses them (core/nodecache.py).

Only node types known to be thread safe run on the pool (``PARALLEL_MODULES``, or ``parallel_safe``); others
run on the calling thread, one at a time, in a safe order. Nothing here imports Qt or Warp.
"""

from __future__ import annotations

import heapq
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

_PARALLEL_TYPES: set[str] = set()


def parallel_safe(type_name: str) -> None:
    """Let nodes of this type cook on the thread pool: their cook must not change its inputs or shared state."""
    _PARALLEL_TYPES.add(type_name)


# after parallel_safe: importing the node library calls it, also when this module is the first one imported
from . import nodegraph as G  # noqa: E402
from . import progress  # noqa: E402
from .nodecache import NodeCache, fully_keyed, goes_to_disk  # noqa: E402

# modules whose node cooks are pure numpy / Rust work on their own copies: safe to run side by side
PARALLEL_MODULES = {"orrunfx.core.geo_nodes"}
_pool: ThreadPoolExecutor | None = None
_pool_size = 0
_pool_lock = threading.Lock()
_local = threading.local()  # .worker: this thread is a pool worker (a nested cook then runs inline)


class CookCancelled(G.GraphError):
    """The cook was cancelled between nodes; nothing was added to the cache."""


def runs_in_parallel(t: G.NodeType) -> bool:
    return t.name in _PARALLEL_TYPES or getattr(t.cook, "__module__", None) in PARALLEL_MODULES


def default_workers() -> int:
    """``ORRUNFX_GRAPH_WORKERS`` (1 = the old one-at-a-time cook), else up to 8 threads."""
    env = os.environ.get("ORRUNFX_GRAPH_WORKERS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(8, os.cpu_count() or 1))


def _get_pool(n: int) -> ThreadPoolExecutor:
    global _pool, _pool_size
    with _pool_lock:
        if _pool is None or _pool_size < n:
            # a bigger pool replaces the old one, which is left running: a cook may still be submitting to it
            _pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="orrunfx-graph",
                                       initializer=lambda: setattr(_local, "worker", True))
            _pool_size = n
        return _pool


class Evaluator:
    """Cooks the nodes that ``targets`` need, at one frame. One evaluator = one pass.

    ``cache`` (content key -> outputs) is read and, after a successful pass, added to (``run`` returns; the
    caller decides about pruning, as ``Graph.cook`` does). ``res`` gets ``cooked``/``reused`` in serial order.
    """

    def __init__(self, graph: G.Graph, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0,
                 workers: int | None = None, retain: str = "all", cancel: threading.Event | None = None,
                 on_node: Callable[[str, float, bool], None] | None = None, res: G.Cooked | None = None,
                 disk: NodeCache | None = None):
        if retain not in ("all", "targets"):
            raise ValueError("retain must be 'all' or 'targets'")
        self.g = graph
        self.cache = cache if cache is not None else {}
        self.res = res if res is not None else G.Cooked()
        self.run_ = G._Run(graph, self.cache, self.res, frame, fps)
        self.workers = default_workers() if workers is None else max(1, int(workers))
        if getattr(_local, "worker", False):
            self.workers = 1  # a cook inside a pool worker (an asset node): never wait on the pool from it
        self.retain, self.cancel, self.on_node = retain, cancel, on_node
        self.timings: dict[str, float] = {}
        self.wall = 0.0
        self.plan: list[str] = []
        self._ups_memo: dict[str, list[str]] = {}
        self.disk = disk
        self._keyed: dict[str, bool] = {}
        self.from_disk: list[str] = []  # nodes this pass read from the disk cache (they count as reused)
        self.to_disk: list[str] = []  # nodes queued for writing to it

    # -- planning --------------------------------------------------------------------------------
    @property
    def keys(self) -> dict[str, str]:
        return self.run_.keys

    @property
    def values(self) -> dict[str, dict]:
        return self.run_.values

    def _ups(self, node_id: str) -> list[str]:
        """Upstream nodes in the order the serial walk reads them (input sockets, then wires)."""
        got = self._ups_memo.get(node_id)
        if got is not None:
            return got
        # wired inputs; a zone end reads what its zone reads, a baked Bake nothing (core/zones.py)
        got = self._ups_memo[node_id] = G.deps(self.run_, node_id)
        return got

    def _make_keys(self, targets: list[str]) -> None:
        """Content keys for everything upstream of the targets, inputs first (so ``_Run.key`` never recurses)."""
        ups = {}
        todo, seen = list(targets), set(targets)
        while todo:
            k = todo.pop()
            u = ups[k] = [e["from"] for s in self.g.type_of(k).inputs for e in self.run_.incoming(k, s.name)]
            for x in u:
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        keyed = self._keyed
        for k in G._topo(list(targets), ups):
            self.run_.key(k)
            # the key says all about the result only when every node upstream is fully keyed (no asset or plugin)
            keyed[k] = fully_keyed(self.g.type_of(k)) and all(keyed.get(u, False) for u in ups[k])

    def _make_plan(self, targets: list[str]) -> list[str]:
        """The nodes this pass touches, in the serial walk's order: depth first from each target, inputs before
        the node, stopping at nodes the cache answers (their upstream is not cooked)."""
        plan, state = [], {}
        for root in targets:
            if root in state:
                continue
            stack = [(root, False)]
            while stack:
                k, done = stack.pop()
                if done:
                    state[k] = 2
                    plan.append(k)
                    continue
                if k in state:
                    continue
                state[k] = 1
                stack.append((k, True))
                if self.keys[k] in self.cache or self._load(k):
                    continue
                # push in reverse so the first input is visited first, as in the serial walk
                stack += [(u, False) for u in reversed(self._ups(k)) if u not in state]
        return plan

    def _disk_ok(self, k: str) -> bool:
        return self.disk is not None and self._keyed.get(k, False) and goes_to_disk(self.g.type_of(k))

    def _load(self, k: str) -> bool:
        """Fill the memory cache from the disk cache for node ``k`` if it is there."""
        if not self._disk_ok(k) or not self.disk.has(self.keys[k]):
            return False
        out = self.disk.get(self.keys[k])
        if out is None:
            return False
        self.cache[self.keys[k]] = out
        self.from_disk.append(k)
        return True

    # -- running ---------------------------------------------------------------------------------
    def run(self, targets: Iterable[str]) -> dict[str, dict]:
        """Cook ``targets`` (and what feeds them): ``{target: {output name: value}}``."""
        t0 = time.perf_counter()
        targets = list(dict.fromkeys(targets))
        for k in targets:
            self.g._node(k)
        self._make_keys(targets)
        self.plan = plan = self._make_plan(targets)
        index = {k: i for i, k in enumerate(plan)}
        hit = {k for k in plan if self.keys[k] in self.cache}
        users: dict[str, list[str]] = {k: [] for k in plan}
        waiting: dict[str, int] = {}
        for k in plan:
            if k in hit:
                continue
            ups = set(self._ups(k))
            waiting[k] = len(ups)
            for u in ups:
                users[u].append(k)
        left = {k: len(set(v)) for k, v in users.items()}
        keep = set(targets)
        values, timings = self.values, self.timings
        failed: dict[int, BaseException] = {}
        done_q: queue.Queue = queue.Queue()
        pool = _get_pool(self.workers) if self.workers > 1 else None
        par = {k for k in plan if k not in hit and pool is not None and runs_in_parallel(self.g.type_of(k))}
        ready_par: list[int] = []  # heaps of plan indexes ready to cook: for the pool, for this thread
        ready_ser: list[int] = []
        running = 0

        def ready(k: str) -> None:
            heapq.heappush(ready_par if k in par else ready_ser, index[k])

        def finish(k: str) -> None:
            for u in users[k]:
                waiting[u] -= 1
                if waiting[u] == 0:
                    ready(u)
            if self.retain == "targets" and k not in hit:  # a cache hit read nothing upstream
                for u in set(self._ups(k)):
                    left[u] -= 1
                    if left[u] == 0 and u not in keep:
                        values.pop(u, None)

        def cook(k: str) -> tuple[str, Any, float, bool]:
            s = time.perf_counter()
            try:
                out = self.run_.cook_one(k, values.__getitem__)
                return k, out, time.perf_counter() - s, True
            except Exception as e:  # noqa: BLE001  (handed back to the scheduler, re-raised there; Ctrl+C is not held)
                return k, e, time.perf_counter() - s, False

        def settle(item: tuple[str, Any, float, bool]) -> None:
            k, out, sec, ok = item
            timings[k] = sec
            if ok:
                values[k] = out
                if self._disk_ok(k) and self.disk.put(self.keys[k], out, sec, slot=f"{k}@{self.run_.frame}"):
                    self.to_disk.append(k)
                if self.on_node is not None:
                    self.on_node(k, sec, False)
                finish(k)
            else:
                failed[index[k]] = out

        for k in plan:
            if k in hit:
                values[k] = self.cache[self.keys[k]]
                timings[k] = 0.0
                if self.on_node is not None:
                    self.on_node(k, 0.0, True)
        # nodes that wait for nothing first, then what the cached nodes free: a node must be queued only once, or it
        # cooks twice and counts twice as finished, and a node after it starts before its other inputs are there
        for k in [k for k in plan if k not in hit and waiting[k] == 0]:
            ready(k)
        for k in plan:
            if k in hit:
                finish(k)

        with progress.node_steps(len(waiting)) as begin:
            while ready_par or ready_ser or running:
                if self.cancel is not None and self.cancel.is_set() or progress.stopped():
                    ready_par.clear()
                    ready_ser.clear()  # what is cancelled never runs
                first_fail = min(failed) if failed else len(plan)
                while ready_par and ready_par[0] >= first_fail:  # past a failure: never runs (serial order)
                    ready_par.clear()
                while ready_ser and ready_ser[0] >= first_fail:
                    ready_ser.clear()
                if ready_par and not running and not ready_ser and len(ready_par) == 1:
                    ready_ser.append(heapq.heappop(ready_par))  # a lone node (a chain): no hand-off to the pool
                while ready_par and running < self.workers:  # the pool may be bigger: hold to this cook's share
                    i = heapq.heappop(ready_par)
                    if i >= first_fail:
                        continue
                    running += 1
                    begin(self.g.type_of(plan[i]).label)
                    pool.submit(cook, plan[i]).add_done_callback(lambda f: done_q.put(f.result()))
                if ready_ser:  # nodes that must cook on this thread, smallest index first, one per loop
                    i = heapq.heappop(ready_ser)
                    begin(self.g.type_of(plan[i]).label)
                    settle(cook(plan[i]))
                elif running:
                    settle(done_q.get())
                    running -= 1
                while running and not done_q.empty():
                    settle(done_q.get())
                    running -= 1

        self.wall = time.perf_counter() - t0
        if len(timings) < len(plan) and not failed:
            progress.check()
        if self.cancel is not None and self.cancel.is_set() and len(timings) < len(plan):
            raise CookCancelled("cook cancelled")
        if failed:
            i = min(failed)
            try:  # the node that broke, for an edit kept broken (commands._edit) and its red node
                failed[i].node = plan[i]  # ty: ignore[missing-attribute]
            except (AttributeError, TypeError):
                pass
            raise failed[i]
        for k in plan:
            (self.res.reused if k in hit else self.res.cooked).append(k)
        return {k: values[k] for k in targets}

    def store(self) -> None:
        """Add this pass's values to the cache (as the serial walk does after a cook)."""
        for k, v in self.values.items():
            self.cache[self.keys[k]] = v

    def profile(self) -> dict:
        """Seconds per node, slowest first, and the longest input chain (the floor no thread count beats)."""
        crit: dict[str, float] = {}
        for k in self.plan:
            crit[k] = self.timings.get(k, 0.0) + max((crit[u] for u in self._ups(k) if u in crit), default=0.0)
        busy = sum(self.timings.values())
        reused = set(self.res.reused)
        return {"wall_s": self.wall, "busy_s": busy, "critical_path_s": max(crit.values(), default=0.0),
                "workers": self.workers, "cooked": len(self.res.cooked), "reused": len(self.res.reused),
                "from_disk": len(self.from_disk),
                "nodes": sorted(({"node": k, "type": self.g.type_of(k).name, "s": round(s, 6),
                                  "reused": k in reused} for k, s in self.timings.items()),
                                key=lambda d: -d["s"])}
