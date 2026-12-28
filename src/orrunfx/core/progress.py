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

import threading
from collections.abc import Callable, Iterator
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
def reporting(fn: Reporter | None, stop: Callable[[], bool] | None = None) -> Iterator[None]:
    """Send this thread's reports to fn (None: to nobody) until the block ends. ``stop``: true once the work is not wanted any
    more (without one, whatever stopped it before still does)."""
    prev, was = current(), getattr(_local, "stop", None)
    _local.fn = fn
    _local.stop = stop or was
    try:
        yield
    finally:
        _local.fn, _local.stop = prev, was
