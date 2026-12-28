# SPDX-License-Identifier: GPL-3.0-or-later
"""Every kernel of the compiled core gives the answers saved in tests/data/native/reference.npz (native_cases.py),
and a missing or outdated core is refused with a message that says what to do."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest

import native_cases as N
from orrunfx.core import native

ROOT = Path(__file__).resolve().parents[2]

# Answers that are the same bits everywhere: whole numbers, or sums and products of the inputs in a fixed order.
EXACT = {
    "transform_points", "unit_rows", "any_out_of_range", "segment_first", "segment_reduce", "segment_reduce_into",
    "chunk_bounds", "morton_order", "morton_codes", "lod_cluster", "lod_select", "unique_pairs",
    "concat_bytes", "concat_offset_i64", "CacheWriter",
    "CacheReader", "tile_dilate", "bc7_encode", "bc7_decode", "bc4_encode", "bc4_decode",
    "land_noise", "land_layers", "tiff_lzw", "chunks with NaN and a box", "lod_select tables", "cache file bytes", "brick edits",
}
# Written to agree within rounding only (docs/NATIVE_CORE.md): solvers, eigenvectors, a hierarchy's own order.
ROUNDED = {"sdf_eval", "SdfProgram", "tile_lsq", "winding_inside", "cliff_cut", "ground_heights"}
# The others have the same bits on one machine, but their inputs use sines, whose last bit depends on the machine.


@cache
def _reference() -> dict[str, list[np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    with np.load(N.REFERENCE) as z:
        for key in z.files:
            name, _, i = key.rpartition(".")
            out.setdefault(name, {})[int(i)] = z[key]
    return {k: [v[i] for i in range(len(v))] for k, v in out.items()}


def _agree(got: np.ndarray, want: np.ndarray, name: str) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, name
    if name in EXACT or got.dtype.kind not in "fiub":
        assert got.tobytes() == want.tobytes() or np.array_equal(got, want, equal_nan=got.dtype.kind == "f"), name
    elif got.dtype.kind == "f":
        rtol, atol = (1e-3, 1e-5) if name in ROUNDED else (1e-5, 1e-5) if got.dtype == np.float32 else (1e-9, 1e-9)
        np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=name)
    else:  # a sine's last bit may turn a rounding, once in a while
        assert np.count_nonzero(got != want) <= max(1, 0.002 * got.size), name


@pytest.mark.parametrize("name", [*sorted(N.CALLS), *N.MORE])
def test_the_core_gives_the_saved_answers(name, monkeypatch):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)  # the compiled concat at any size
    if name == "MeshBvh":
        return _same_hits(N.answers(name), _reference()[name])
    for got, want in zip(N.answers(name), _reference()[name], strict=True):
        _agree(got, want, name)


def _same_hits(got: list[np.ndarray], want: list[np.ndarray]) -> None:
    """(distance, triangle, barycentrics) of mesh queries: the same places. On an edge or a corner every triangle that shares it
    is right, and which one is named hangs on the last bit of a sine."""
    V, T = N.lumpy_ball()

    def place(face, bary):
        return np.einsum("mk,mkc->mc", bary, V[T[np.maximum(face, 0)]]) * (face >= 0)[:, None]

    for i in range(0, len(want), 3):
        (d, f, b), (d0, f0, b0) = got[i : i + 3], want[i : i + 3]
        for g, w in ((d, d0), (f, f0), (b, b0)):
            assert g.shape == w.shape and g.dtype == w.dtype
        np.testing.assert_allclose(d, d0, rtol=1e-9, atol=1e-9)
        assert np.array_equal(f < 0, f0 < 0)
        np.testing.assert_allclose(place(f, b), place(f0, b0), atol=1e-9)
        same = f == f0
        np.testing.assert_allclose(b[same], b0[same], atol=1e-7)
        assert (b0[~same].min(1) < 1e-9).all() and (b[~same].min(1) < 1e-9).all(), "another triangle, and not at its edge"


def test_a_place_on_an_edge_may_be_of_either_triangle():
    want = _reference()["MeshBvh"]
    _d, f, b = want[:3]
    _V, T = N.lumpy_ball()
    i = int(np.flatnonzero((np.sort(b, 1)[:, 0] < 1e-12) & (np.sort(b, 1)[:, 1] > 0.05))[0])  # nearest to the middle of an edge
    edge = T[f[i]][b[i] > 1e-12]
    other = next(t for t in np.flatnonzero(np.isin(T, edge).sum(1) == 2) if t != f[i])
    share = dict(zip(edge, b[i][b[i] > 1e-12], strict=True))
    got = [w.copy() for w in want]
    got[1][i], got[2][i] = other, [share.get(v, 0.0) for v in T[other]]
    _same_hits(got, want)
    got[2][i] = np.roll(got[2][i], 1)  # another place
    with pytest.raises(AssertionError):
        _same_hits(got, want)


def _kernels() -> set[str]:
    stub = (ROOT / "native" / "orrunfx-core" / "orrunfx_core.pyi").read_text(encoding="utf-8")
    return set(re.findall(r"^(?:def|class) (\w+)", stub, re.MULTILINE))


# Sculpt, the FBX reader, the joint limits and normals: tests/sculpt, tests/interchange/test_fbx.py, tests/anatomy/test_rig_limits.py, tests/core/test_native.py
OWN_TESTS = {"vertex_normals", "PoseLimits", "cone_fold", "SculptStroke", "sculpt_changed", "sculpt_correction", "sculpt_correction_stats", "sculpt_layer_distance", "fbx_scene",
             "ring_modes", "ring_bubbles", "water_folding"}  # fmt: skip


def test_every_kernel_is_listed_used_and_checked():
    public = {n for n in dir(native._core) if not n.startswith("_") and callable(getattr(native._core, n))}
    assert public == _kernels(), public ^ _kernels()
    source = "\n".join(f.read_text(encoding="utf-8") for f in (ROOT / "src").rglob("*.py"))
    used = set(re.findall(r'\bcore\("(\w+)"\)', source)) | set(re.findall(r"\b(?:core|_core\(\))\.(\w+)\(", source))
    assert not (public - used), f"kernels nothing in the app calls: {public - used}"
    assert public - OWN_TESTS == set(N.CALLS), (public - OWN_TESTS) ^ set(N.CALLS)
    assert EXACT | ROUNDED <= set(N.CALLS) | set(N.MORE)


def test_a_missing_core_says_how_to_get_it(monkeypatch):
    monkeypatch.setattr(native, "_core", None)
    with pytest.raises(native.NativeCoreMissing, match=r"not installed.*'unit_rows'.*prebuilt wheel"):
        native.unit_rows(np.ones((1, 3)))


def test_an_outdated_core_says_what_it_lacks(monkeypatch):
    import types

    monkeypatch.setattr(native, "_core", types.SimpleNamespace(__version__="0.0.1"))
    with pytest.raises(native.NativeCoreMissing, match="too old: it lacks 'unit_rows'"):
        native.unit_rows(np.ones((1, 3)))


def test_sculpt_and_fbx_say_so_too(monkeypatch):
    from orrunfx.interchange import InterchangeError, fbx_in
    from orrunfx.sculpt import gens
    from orrunfx.sculpt.brushes import StrokeError

    monkeypatch.setattr(native, "_core", None)
    for module, error in ((gens, StrokeError), (fbx_in, InterchangeError)):
        with pytest.raises(error, match="compiled core"):
            module._core()
