# SPDX-License-Identifier: GPL-3.0-or-later
"""Progress of long commands (stepping many frames, contact sheets), for whoever is waiting on them.

A command calls :func:`report` as it goes; the caller that wants to hear it wraps the call in
:func:`reporting`. The MCP server turns reports into MCP progress notifications, the app's worker shows
them in the Agent panel and serves them to a live agent. Reports go to the thread that set them up, so two
callers on two threads never hear each other.

Whoever waits can also stop the work: long commands call :func:`check` between their steps, which raises :class:`Stopped`
once the ``stop`` test given to :func:`reporting` says so.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager

Reporter = Callable[[int, int, str], None]
_local = threading.local()


class Stopped(BaseException):
    """The work was stopped by whoever asked for it. No error of the work: what notes down errors and goes on lets it by."""


def check() -> None:
    """Raise :class:`Stopped` when the caller no longer wants the work under way."""
    stop = getattr(_local, "stop", None)
    if stop is not None and stop():
        raise Stopped("stopped")


def stopped() -> bool:
    """Whether the caller no longer wants the work: for a loop that has to tidy up before it calls :func:`check`."""
    stop = getattr(_local, "stop", None)
    return stop is not None and stop()


@contextmanager
def all_or_nothing() -> Generator[None]:
    """When the block fails or is stopped, what it put on the disk goes again (:func:`take_back`), the last thing first."""
    outer, made = getattr(_local, "made", None), []
    _local.made = made
    try:
        yield
    except BaseException:
        for undo in reversed(made):
            try:
                undo()
            except Exception:  # noqa: BLE001 - why the work ended is what counts
                logging.getLogger(__name__).warning("a stopped or failed command left files behind", exc_info=True)
        raise
    finally:
        _local.made = outer


def take_back(undo: Callable[[], None]) -> None:
    """Something is on the disk now that nobody wants if the command under way comes to nothing: ``undo`` removes it."""
    made = getattr(_local, "made", None)
    if made is not None:
        made.append(undo)


class Steps:
    """The steps of a job, by name. ``next()`` begins each: it stops there when the work is not wanted any more, and says which
    of how many it is. Work inside a step may report what it counts; :func:`where` tells the listener the step."""

    def __init__(self, names: list[str]):
        self.names, self.k = names, 0

    def next(self) -> None:
        check()
        self.k += 1
        at_step(self.k, len(self.names), self.names[self.k - 1])

    def __enter__(self) -> Steps:
        """A job inside another's step: that step is back when the block ends."""
        self.outer = where()
        return self

    def __exit__(self, *_exc) -> None:
        _local.step = self.outer


def at_step(k: int, n: int, name: str) -> None:
    """The work of this thread is at step ``k`` of ``n``."""
    if current() is None:
        return  # nobody listens, so nobody would put the step away again
    _local.step = (k, n, name)
    report(k - 1, n, name)


@contextmanager
def node_steps(n: int) -> Generator[Callable[[str], None]]:
    """For a cook of ``n`` nodes: call what this gives with each node's name as it begins."""
    k, tell = 0, getattr(_local, "nodes", False) and where() is None

    def begin(name: str) -> None:
        nonlocal k
        k += 1
        if tell:
            at_step(k, n, name)

    try:
        yield begin
    finally:
        if tell:
            _local.step = None


def where() -> tuple[int, int, str] | None:
    """The step this thread's work is at: which, of how many, its name."""
    return getattr(_local, "step", None)


def carried(fn: Callable) -> Callable:
    """``fn`` for another thread of the same work: it stops there when the work of this thread is stopped."""
    stop = getattr(_local, "stop", None)

    def run(*args):
        with reporting(None, stop):
            return fn(*args)

    return run


def current() -> Reporter | None:
    return getattr(_local, "fn", None)


def report(done: int, total: int, message: str = "") -> None:
    fn = current()
    if fn is not None:
        try:
            fn(done, total, message)
        except Exception:  # noqa: BLE001 - a listener's hiccup must never fail the command
            pass


def step(name: str, done: int = 0, total: int = 1) -> None:
    """``done`` of ``total`` parts of the step ``name`` are finished; :class:`Stopped` when the work is no longer wanted."""
    check()
    report(done, total, name)


@contextmanager
def reporting(fn: Reporter | None, stop: Callable[[], bool] | None = None, nodes: bool = False) -> Generator[None]:
    """Send this thread's reports to fn (None: to nobody) until the block ends. ``stop``: true once the work is not wanted any
    more (without one, whatever stopped it before still does). ``nodes``: the nodes a scene cooks are steps too, when the
    work names none of its own."""
    prev, was, step, had = current(), getattr(_local, "stop", None), where(), getattr(_local, "nodes", False)
    _local.nodes = nodes
    _local.fn = fn
    _local.step = None
    _local.stop = stop or was
    try:
        yield
    finally:
        _local.fn, _local.stop, _local.step, _local.nodes = prev, was, step, had
