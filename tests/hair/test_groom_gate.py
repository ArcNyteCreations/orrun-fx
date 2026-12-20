# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H3 gate (small): a scripted brush session meets the groom measures."""

import pytest

from orrunfx.hair import groom_gate


def _gpu_or_skip(monkeypatch):
    """The Slang growth kernel needs a Vulkan device (lavapipe will do: ORRUNFX_HAIR_GPU=1 forces it)."""
    from orrunfx.core import vulkan_backend

    try:
        ok = vulkan_backend.pick().usable
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        pytest.skip("no Vulkan device (install mesa-vulkan-drivers)")


def test_groom_session_gate_small():
    res = groom_gate.run(fibres=5000)
    assert len(res["strokes"]) == 5
    for name, ok in res["checks"].items():
        if name != "stroke updates fast":  # speed is reported by the gate, not asserted in unit tests
            assert ok, (name, res)


def test_gpu_growth_matches_numpy(monkeypatch):
    import numpy as np

    from orrunfx.hair import gate, kind
    from orrunfx.hair.grow import grow_paths

    _gpu_or_skip(monkeypatch)
    _V, _F, field, roots = gate.head_groom(400, 0)
    hair = kind("hair")
    monkeypatch.setenv("ORRUNFX_HAIR_GPU", "0")
    a = grow_paths(roots, field, hair, length=0.15, length_jitter=0.0)
    monkeypatch.setenv("ORRUNFX_HAIR_GPU", "1")
    b = grow_paths(roots, field, hair, length=0.15, length_jitter=0.0)
    tip = np.linalg.norm(a[:, -1] - b[:, -1], axis=1)
    assert np.median(tip) < 0.5e-3 and np.percentile(tip, 95) < 2e-3  # same field, float32 and exact distance
    assert (np.linalg.norm(b[:, 1:], axis=2) >= gate.HEAD_R).all()  # outside the skin


@pytest.mark.gpu
@pytest.mark.serial  # a speed limit: timed alone, not beside 8 workers sharing the 4090
def test_groom_session_twenty_thousand_on_gpu():
    from orrunfx_testing import check_speed

    res = groom_gate.run(fibres=20_000)
    assert res["device"] == "gpu"
    for name, ok in res["checks"].items():
        if name != "stroke updates fast":
            assert ok, (name, res)
    check_speed(res["update_s"] <= groom_gate.LIMITS["update_s_20k_gpu"],
                f"median stroke update {res['update_s'] * 1000:.0f} ms on 20k fibres (limit 100 ms)")


def test_gpu_growth_matches_numpy_past_an_open_edge(monkeypatch):
    """Scales grown toward the edge of an open patch: past the edge the Warp path measured the Euclidean
    distance to the edge as depth and lifted the tips a centimetre off the skin (gpu-tests, scale gate); the Slang
    kernel keeps that fix."""
    import numpy as np

    from orrunfx.core.commands import Engine
    from orrunfx.hair import Strands

    _gpu_or_skip(monkeypatch)
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("ORRUNFX_HAIR_GPU", flag)
        e = Engine()
        e.create_node("grid", "body", {"size": [0.2, 0.2, 0], "rows": 41, "columns": 41})
        e.create_node("hair_roots", "roots", {"count": 300, "seed": 1, "even": True})
        e.create_node("groom_fibres", "groom", {"kind": "scale", "flow": [1.0, 0.0, 0.0]})
        for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
                  ("body", "geometry", "groom", "skin")]:
            e.connect(*a)
        out[flag] = Strands.from_geometry(e.geometry("groom")).points
    assert np.abs(out["0"] - out["1"]).max() < 1e-5


def test_ribbon_normals_stay_whole_where_a_fibre_stands_off_the_skin():
    """A fibre standing square off the skin has no "skin normal across it": the normal carried from the point
    before takes over (a degenerate normal twisted raised feathers 90 degrees on the GPU)."""
    import numpy as np

    from orrunfx.hair.grow import _ribbon_normals

    T = np.zeros((1, 5, 3))
    T[0, :2] = [1.0, 0.0, 0.0]
    T[0, 2:] = [0.0, 0.0, 1.0]  # turns straight up, along the skin normal
    up = np.tile([0.0, 0.0, 1.0], (1, 5, 1))
    N = _ribbon_normals(T, up)
    assert np.allclose(np.linalg.norm(N, axis=2), 1.0)
    assert np.allclose(np.sum(N * T, 2), 0.0, atol=1e-9)
    assert np.allclose(N[0, 0], [0.0, 0.0, 1.0])
    T2 = np.tile([1.0, 0.0, 0.0], (1, 5, 1))
    assert np.allclose(_ribbon_normals(T2, up + [0, 0.05, 0]), _ribbon_normals(T2, up + [0, 0.05, 0]))
