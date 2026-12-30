# SPDX-License-Identifier: GPL-3.0-or-later
"""``scipy.optimize.linprog`` for every thread, solved on one thread that lives as long as the process.

SciPy's solver (HiGHS) keeps data per thread. Its Windows build frees that data twice over when a thread that solved something
ends, and the app goes down some time later, anywhere (``tests/destruction`` on Windows, 2026-12-29; page heap put it in
``_highspy/_core`` at the thread's end). So nothing else may call HiGHS: ``linprog``, ``milp`` or ``highspy``
(tests/core/test_lp.py)."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from typing import Any

_asked: queue.SimpleQueue = queue.SimpleQueue()
_thread: threading.Thread | None = None
_one = threading.Lock()


def _solve() -> None:
    while True:
        answer, args, kwargs = _asked.get()
        try:
            from scipy.optimize import linprog as solve  # (in here, so that the caller hears when it fails)

            answer.set_result(solve(*args, **kwargs))
        except BaseException as err:  # the caller's to hear, and this thread goes on
            answer.set_exception(err)
        del answer, args, kwargs


def linprog(*args: Any, **kwargs: Any) -> Any:
    """SciPy's ``linprog``, from any thread."""
    global _thread
    with _one:
        if _thread is None or not _thread.is_alive():  # (a forked process has none)
            _thread = threading.Thread(target=_solve, name="linear programs", daemon=True)  # never told to end, nor waited for at exit
            _thread.start()
    answer: Future = Future()
    _asked.put((answer, args, kwargs))
    return answer.result()
