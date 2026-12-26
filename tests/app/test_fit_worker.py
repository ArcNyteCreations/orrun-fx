# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit Outfit from the app: the play process gives the cloth solver back first (it runs one simulation at a time)."""

from orrunfx.app.worker import SimWorker
from orrunfx.core.commands import Engine


def test_a_fitting_ends_the_play_process(monkeypatch):
    e = Engine()
    w = SimWorker(e, sim_process=True)
    order = []

    class Live:
        def close(self):
            order.append("closed")

    w.live = Live()
    monkeypatch.setattr(e, "fit_outfit", lambda **a: order.append("fitted"), raising=False)
    w._run("fit_outfit", {"name": "Ann"})
    assert order == ["closed", "fitted"] and w.live is None
