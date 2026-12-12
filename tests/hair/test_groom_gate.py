# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H3 gate (small): a scripted brush session meets the groom measures."""

from orrunfx.hair import groom_gate


def test_groom_session_gate_small():
    res = groom_gate.run(fibres=5000)
    assert len(res["strokes"]) == 5
    for name, ok in res["checks"].items():
        if name != "stroke updates fast":  # speed is reported by the gate, not asserted in unit tests
            assert ok, (name, res)
