# SPDX-License-Identifier: GPL-3.0-or-later
"""core/lp.py: SciPy's HiGHS runs on one thread that never ends."""

import re
import threading
from pathlib import Path

import numpy as np
import pytest

import orrunfx
from orrunfx.core import lp


def test_every_thread_gets_its_own_answer_from_one_thread_that_stays():
    got = {}

    def ask(k):
        got[k] = lp.linprog([-1.0], A_ub=[[1.0]], b_ub=[k]).x[0], lp._thread

    threads = [threading.Thread(target=ask, args=(k,)) for k in range(1, 9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    np.testing.assert_allclose([got[k][0] for k in range(1, 9)], range(1, 9))
    assert {id(t) for _x, t in got.values()} == {id(lp._thread)}
    assert lp._thread.is_alive() and lp._thread.daemon


def test_a_bad_question_is_told_and_the_next_one_still_answered():
    with pytest.raises(ValueError):
        lp.linprog([1.0], A_ub=[[1.0, 2.0]], b_ub=[1.0])
    assert lp.linprog([1.0], bounds=[(2, 3)]).x[0] == pytest.approx(2)


def test_nothing_else_calls_highs():
    """A thread that called it corrupts the heap on Windows when it ends."""
    root = Path(orrunfx.__file__).parent
    calls = re.compile(r"scipy\.optimize\S* import .*\b(linprog|milp)\b|optimize\.(linprog|milp)\b|\bhighspy\b")
    found = [str(p.relative_to(root)) for p in root.rglob("*.py") if calls.search(p.read_text("utf-8"))]
    assert found == [str(Path("core/lp.py"))]
