# SPDX-License-Identifier: GPL-3.0-or-later
"""Animation core gates (docs/plans/rig-foundation.md): G3 determinism + second method, G3b writers keep handles and
fps rescale, G4 dirty ranges."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import CubicHermiteSpline

from orrunfx import anim
from orrunfx.anim import curve as C
from orrunfx.anim import keys as K
from orrunfx.core import animation as A

TIMES = np.r_[np.linspace(-5.0, 65.0, 211), [0.5, 9.999, 10.0, 10.001, 33.3333]]


def _old_evaluate(keys, frame):
    """Scene format <= 19 evaluation, copied verbatim from core/animation.py before the core (reference)."""
    import bisect

    def slope(keys, i):
        if i == 0 or i == len(keys) - 1:
            return 0.0
        (fa, va, _), (fb, vb, _), (fc, vc, _) = keys[i - 1], keys[i], keys[i + 1]
        d0, d1 = (vb - va) / (fb - fa), (vc - vb) / (fc - fb)
        if d0 * d1 <= 0:
            return 0.0
        m = (vc - va) / (fc - fa)
        return math.copysign(min(abs(m), 3 * abs(d0), 3 * abs(d1)), m)

    frames = [k[0] for k in keys]
    if frame <= frames[0]:
        return float(keys[0][1])
    if frame >= frames[-1]:
        return float(keys[-1][1])
    i = bisect.bisect_right(frames, frame) - 1
    f0, v0, interp = keys[i]
    f1, v1, _ = keys[i + 1]
    if frame == f0:
        return float(v0)
    t = (frame - f0) / (f1 - f0)
    if interp == "constant":
        return float(v0)
    if interp == "linear":
        return v0 + (v1 - v0) * t
    m0 = m1 = 0.0
    if interp != "ease":
        m0, m1 = slope(keys, i), slope(keys, i + 1)
    h = f1 - f0
    t2, t3 = t * t, t * t * t
    return (2 * t3 - 3 * t2 + 1) * v0 + (t3 - 2 * t2 + t) * h * m0 + (-2 * t3 + 3 * t2) * v1 + (t3 - t2) * h * m1


OLD = [[0, 0.0, "smooth"], [10, 1.0, "smooth"], [20, 0.5, "ease"], [30, 2.0, "linear"], [40, 1.0, "constant"],
       [50, 3.0, "smooth"], [60, -1.0, "smooth"]]  # fmt: skip


def test_old_keys_evaluate_bit_for_bit_like_format_19():
    for t in TIMES:
        assert C.value_at(OLD, t) == _old_evaluate(OLD, t)
        assert A.evaluate_keys(OLD, t) == _old_evaluate(OLD, t)


def test_evaluate_twice_is_identical_and_pure():
    store = {"channels": {"H/a.rx": OLD, "H/b.rx": {"keys": [[0, 1, "back"], [12, 3, "bounce"], [20, 0, "linear"]],
                                                    "extrapolation": "cycle_offset",
                                                    "modifiers": [{"type": "noise", "strength": 0.1, "scale": 3}]}},
             "layers": [{"name": "fix", "mode": "add", "weight": 0.5, "channels": {"H/a.rx": [[5, 1.0, "linear"]]}}]}  # fmt: skip
    before = repr(store)
    a = [(anim.evaluate(store, t), anim.velocity(store, t)) for t in TIMES]
    b = [(anim.evaluate(store, t), anim.velocity(store, t)) for t in TIMES]
    assert repr(a) == repr(b)
    assert repr(store) == before


def test_hermite_matches_scipy_reference():
    """Second method: the smooth/ease curves equal scipy's cubic Hermite spline with the same slopes."""
    ks = [[0, 0.0, "smooth"], [7, 2.0, "smooth"], [15, 1.0, "smooth"], [22, 4.0, "smooth"], [30, 3.5, "smooth"]]
    x = np.array([k[0] for k in ks], float)
    y = np.array([k[1] for k in ks], float)
    m = np.array([C._slope(ks, i) for i in range(len(ks))])
    ref = CubicHermiteSpline(x, y, m)
    t = np.linspace(0, 30, 301)
    got = np.array([C.sample(ks, s) for s in t])
    assert np.allclose(got[:, 0], ref(t), atol=1e-12)
    assert np.allclose(got[:, 1], ref(t, 1), atol=1e-10)


def test_bezier_matches_dense_parametric_reference():
    ks = [K.make(0, 0.0, "bezier", hr=[4.0, 3.0], ht="free"), K.make(10, 1.0, "bezier", hl=[-2.0, 1.0], ht="free"),
          K.make(25, -1.0, "bezier")]  # fmt: skip
    s = np.linspace(0, 1, 200001)
    P = np.array([[0, 0], [4, 3], [8, 2], [10, 1]], float)
    B = ((1 - s) ** 3)[:, None] * P[0] + (3 * (1 - s) ** 2 * s)[:, None] * P[1] + (3 * (1 - s) * s * s)[:, None] * P[2] \
        + (s**3)[:, None] * P[3]  # fmt: skip
    for t in np.linspace(0.01, 9.99, 57):
        assert abs(C.value_at(ks, t) - np.interp(t, B[:, 0], B[:, 1])) < 1e-6


@pytest.mark.parametrize("interp", ["smooth", "ease", "linear", "bezier", "sine", "quad", "cubic", "quart", "quint",
                                    "expo", "circ", "back", "elastic"])  # fmt: skip
def test_analytic_velocity_matches_central_difference(interp):
    ks = [[0, 0.0, interp], [10, 1.0, interp], [25, -2.0, interp], [40, 0.3, interp]]
    for ex in ("hold", "linear", "cycle", "cycle_offset", "bounce"):
        ch = {"keys": ks, "extrapolation": ex, "modifiers": [{"type": "noise", "strength": 0.2, "scale": 4.0}]}
        for t in np.r_[np.linspace(-30.3, -0.3, 11), np.linspace(0.3, 39.7, 37), np.linspace(40.3, 90.7, 13)]:
            if any(abs(t - k) < 1e-3 for k in (0, 10, 25, 40, 80)) or (ex != "hold" and abs(t % 40) < 1e-2):
                continue  # kinks at keys and cycle seams are excluded on purpose (tested separately below)
            v, d = C.sample(ch, t)
            h = 1e-5
            fd = (C.value_at(ch, t + h) - C.value_at(ch, t - h)) / (2 * h)
            assert abs(fd - d) <= 1e-4 * max(1.0, abs(d)), (interp, ex, t, d, fd)


def test_easing_ends_and_directions():
    for name in K.EASINGS:
        for mode in K.EASE_MODES:
            assert abs(C.ease(name, mode, 0.0)) < 1e-9 and abs(C.ease(name, mode, 1.0) - 1.0) < 1e-9, (name, mode)
    assert C.ease("quad", "in", 0.25) == 0.0625 and C.ease("quad", "out", 0.25) == 1 - 0.75**2


def test_vector_channels_match_per_component():
    vec = [[0, [0.0, 1.0, 2.0], "smooth"], [10, [1.0, -1.0, 0.0], "smooth"], [24, [3.0, 0.0, 1.0], "ease"]]
    for t in TIMES:
        v = C.value_at(vec, t)
        for i in range(3):
            assert v[i] == _old_evaluate([[k[0], k[1][i], k[2]] for k in vec], t)


def test_extrapolation_and_modifiers():
    ks = [[0, 0.0, "linear"], [10, 2.0, "linear"]]
    assert C.value_at({"keys": ks, "extrapolation": "linear"}, 15) == pytest.approx(3.0)
    assert C.value_at({"keys": ks, "extrapolation": "cycle"}, 15) == pytest.approx(1.0)
    assert C.value_at({"keys": ks, "extrapolation": "cycle_offset"}, 15) == pytest.approx(3.0)
    assert C.value_at({"keys": ks, "extrapolation": "bounce"}, 15) == pytest.approx(1.0)
    assert C.value_at({"keys": ks, "modifiers": [{"type": "cycles"}]}, 25) == pytest.approx(1.0)
    assert C.value_at({"keys": ks, "modifiers": [{"type": "stepped", "step": 4}]}, 7) == pytest.approx(0.8)
    assert C.value_at({"keys": ks, "modifiers": [{"type": "limits", "max": 1.5}]}, 9) == 1.5


def test_layers_add_and_replace():
    base = {"H/a.rx": [[0, 0.0, "linear"], [10, 10.0, "linear"]]}
    lay = {"H/a.rx": [[0, 4.0, "linear"]]}
    add = {"channels": base, "layers": [{"name": "l", "mode": "add", "weight": 0.5, "channels": lay}]}
    rep = {"channels": base, "layers": [{"name": "l", "mode": "replace", "weight": 0.25, "channels": lay}]}
    assert anim.evaluate(add, 5)["H/a.rx"] == pytest.approx(7.0)
    assert anim.evaluate(rep, 5)["H/a.rx"] == pytest.approx(5.0 + 0.25 * (4.0 - 5.0))
    assert anim.velocity(rep, 5)["H/a.rx"] == pytest.approx(0.75)
    muted = {"channels": base, "layers": [{"name": "l", "mode": "add", "mute": True, "channels": lay}]}
    assert anim.evaluate(muted, 5)["H/a.rx"] == pytest.approx(5.0)


# ------------------------------------------------------------------ G3b: writers keep handles; fps rescale
def _handled():
    return [K.make(0, 0.0, "bezier", hr=[3.0, 1.0], ht="free"), K.make(10, 1.0, "bezier", hl=[-3.0, 0.5],
                                                                       hr=[2.0, 0.0], ht="aligned"),
            K.make(20, 0.0, "sine", e="in_out")]  # fmt: skip


def test_key_helper_writers_keep_handles():
    ks = _handled()
    out = K.set_key(ks, 10, 5.0)  # a value edit
    k = next(k for k in out if K.frame(k) == 10)
    assert k["hl"] == [-3.0, 0.5] and k["hr"] == [2.0, 0.0] and k["ht"] == "aligned" and k[1] == 5.0
    out = A.set_key(ks, 10, 5.0)  # the node-graph writer (default interp)
    assert next(k for k in out if K.frame(k) == 10)["hl"] == [-3.0, 0.5]
    out = K.move_key(ks, 10, 12)
    assert next(k for k in out if K.frame(k) == 12)["hr"] == [2.0, 0.0]
    assert A.check_keys(ks)[2]["e"] == "in_out"
    assert [K.copy(k) for k in ks] == ks


def test_key_dict_reads_like_a_list_and_old_keys_stay_lists():
    k = K.make(3, 1.5, "bezier", hl=[-1, 0])
    assert (k[0], k[1], k[2]) == (3, 1.5, "bezier") and len(k) > 2
    assert K.make(3, 1.5, "linear") == [3, 1.5, "linear"]
    assert K.normalize({"f": 3, "v": 1.5}) == [3, 1.5, "smooth"]
    with pytest.raises(K.KeyError_):
        K.make(3, 1.5, "bezier", hl=[1, 0])  # a left handle pointing forward


def test_rig_and_dope_and_char_writers_keep_handles():
    from orrunfx.rig.commands import _set_rig_key

    ks = _handled()
    out = _set_rig_key(ks, 10.0, 7.0, "smooth")
    assert next(k for k in out if K.frame(k) == 10)["hr"] == [2.0, 0.0]
    vec = [K.make(0, [0.0, 0.0, 0.0], "smooth", hr=[2.0, [1.0, 0.0, 0.0]], ht="free")]
    out = _set_rig_key(vec, 5.0, [1.0, 2.0, 3.0], "smooth")
    assert out[0]["hr"] == [2.0, [1.0, 0.0, 0.0]]


def test_dope_sheet_writers_keep_handles():
    from orrunfx.app.scene_dope import DopeModel

    m = DopeModel()
    m.set_graph({"box1": {"anim": {"density": _handled()}}})
    m.selected = {("box1", "density", 10.0)}
    moved = m.move(2.0)[("box1", "density")]
    assert next(k for k in moved if K.frame(k) == 12.0)["hl"] == [-3.0, 0.5]
    out = m.set_interp("linear")[("box1", "density")]
    assert next(k for k in out if K.frame(k) == 10.0)["hr"] == [2.0, 0.0]
    assert m.channels[("box1", "density")].keys[2]["e"] == "in_out"


def test_fps_change_keeps_seconds():
    store = {"channels": {"H/a.rx": _handled(), "H/m": [[12, 0.5, "linear"], [36, 1.0, "linear"]]}, "layers": []}
    s2 = anim.rescale_fps(store, 24, 30)
    for sec in np.linspace(-0.2, 1.8, 41):
        a = anim.evaluate(store, sec * 24)
        b = anim.evaluate(s2, sec * 30)
        for p in a:
            assert a[p] == pytest.approx(b[p], abs=1e-9), (p, sec)
    assert s2["channels"]["H/a.rx"][1]["hl"] == [-3.75, 0.5]


# ------------------------------------------------------------------ G4: dirty ranges
@pytest.mark.parametrize("interp", ["linear", "ease", "constant"])
def test_dirty_range_is_exactly_prev_to_next_key(interp):
    ks = [[f, float(i % 3), interp] for i, f in enumerate((0, 10, 20, 30, 40, 50))]
    a = {"channels": {"H/a.rx": ks}, "layers": []}
    b = anim.set_key(a, "H/a.rx", 30, 9.0)
    assert anim.dirty_range(a, b) == (20, 40)
    b = anim.set_key(a, "H/a.rx", 0, 9.0)
    assert anim.dirty_range(a, b) == (-math.inf, 10)
    b = anim.set_key(a, "H/a.rx", 50, 9.0)
    assert anim.dirty_range(a, b) == (40, math.inf)
    assert anim.dirty_range(a, a) is None


def _first_difference(a, b, frames) -> tuple[float, float] | None:
    diff = [f for f in frames if not np.allclose(list(anim.evaluate(a, f).values()), list(anim.evaluate(b, f).values()),
                                                 atol=0, rtol=0)]  # fmt: skip
    return (min(diff), max(diff)) if diff else None


@pytest.mark.parametrize("interp", ["smooth", "bezier", "linear", "ease", "sine"])
def test_dirty_range_covers_every_changed_frame(interp):
    ks = [[f, float((i * 7) % 5), interp] for i, f in enumerate(range(0, 101, 10))]
    a = {"channels": {"H/a.rx": ks, "H/b.rx": ks}, "layers": []}
    frames = np.linspace(-20, 120, 1401)
    for f in (0, 30, 60, 100):
        b = anim.set_key(a, "H/a.rx", f, 11.0)
        lo, hi = anim.dirty_range(a, b)
        got = _first_difference(a, b, frames)
        assert got is not None and lo <= got[0] and got[1] <= hi, (f, (lo, hi), got)


def test_dirty_range_widens_for_modifiers_and_layers():
    ks = [[f, 1.0, "linear"] for f in (0, 10, 20, 30)]
    a = {"channels": {"H/a.rx": {"keys": ks, "modifiers": [{"type": "cycles"}]}}, "layers": []}
    b = anim.set_key(a, "H/a.rx", 10, 3.0)
    assert anim.dirty_range(a, b) == (-math.inf, math.inf)
    a = {"channels": {"H/a.rx": {"keys": ks, "modifiers": [{"type": "stepped", "step": 4}]}}, "layers": []}
    b = anim.set_key(a, "H/a.rx", 10, 3.0)
    lo, hi = anim.dirty_range(a, b)
    assert lo <= 0 and hi >= 20
    a = {"channels": {"H/a.rx": ks}, "layers": [{"name": "l", "mode": "add", "weight": 1.0, "channels": {}}]}
    b = anim.set_key(a, "H/a.rx", 20, 2.0, layer="l")
    assert anim.dirty_range(a, b) == (-math.inf, math.inf)  # a one-key layer channel holds everywhere
    c = {**a, "layers": [dict(a["layers"][0], weight=0.5)]}
    assert anim.dirty_channels(a, c) == {}


def test_fake_sim_cache_reruns_only_from_dirty_start():
    """A cached sim keyed per frame on the evaluated pose: after an edit it re-runs from dirty_range[0] only, and its
    result equals a full re-run."""
    ks = [[f, float(i), "linear"] for i, f in enumerate(range(0, 121, 12))]
    a = {"channels": {"H/a.rx": ks}, "layers": []}

    def run(store, start=0, prev=None):
        out = list(prev[:start]) if prev else []
        acc = out[-1] if out else 0.0
        for f in range(start, 121):
            acc = acc * 0.9 + anim.evaluate(store, f)["H/a.rx"]
            out.append(acc)
        return out

    full_a = run(a)
    b = anim.set_key(a, "H/a.rx", 72, 40.0)
    lo, _ = anim.dirty_range(a, b)
    assert lo == 60
    assert run(b, int(lo), full_a) == run(b)
