# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H3 gate (small): a scripted brush session meets the groom measures."""

import pytest

from orrunfx.hair import groom_gate


def test_groom_session_gate_small():
    res = groom_gate.run(fibres=5000)
    assert len(res["strokes"]) == 5
    for name, ok in res["checks"].items():
        if name != "stroke updates fast":  # speed is reported by the gate, not asserted in unit tests
            assert ok, (name, res)


def test_warp_growth_matches_numpy(monkeypatch):
    import numpy as np

    from orrunfx.hair import gate, kind
    from orrunfx.hair.grow import grow_paths

    pytest.importorskip("warp")
    _V, _F, field, roots = gate.head_groom(400, 0)
    hair = kind("hair")
    monkeypatch.setenv("ORRUNFX_HAIR_WARP", "0")
    a = grow_paths(roots, field, hair, length=0.15, length_jitter=0.0)
    monkeypatch.setenv("ORRUNFX_HAIR_WARP", "1")
    b = grow_paths(roots, field, hair, length=0.15, length_jitter=0.0)
    tip = np.linalg.norm(a[:, -1] - b[:, -1], axis=1)
    assert np.median(tip) < 0.5e-3 and np.percentile(tip, 95) < 2e-3  # same field, float32 and exact distance
    assert (np.linalg.norm(b[:, 1:], axis=2) >= gate.HEAD_R).all()  # outside the skin


@pytest.mark.gpu
def test_groom_session_twenty_thousand_on_gpu():
    from orrunfx_testing import check_speed

    res = groom_gate.run(fibres=20_000)
    assert res["device"] == "cuda"
    for name, ok in res["checks"].items():
        if name != "stroke updates fast":
            assert ok, (name, res)
    check_speed(res["update_s"] <= groom_gate.LIMITS["update_s_20k_gpu"],
                f"median stroke update {res['update_s'] * 1000:.0f} ms on 20k fibres (limit 100 ms)")
