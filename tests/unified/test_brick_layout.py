# SPDX-License-Identifier: GPL-3.0-or-later
"""One brick layout for every reader (docs/BRICK_LAYOUT.md): the numpy, Rust and Warp readers of the runtime
index answer tests/data/unified/brick-layout/expected.npz the same, and agree with the stored Morton keys.

Regenerate the vectors only when the layout changes on purpose: ``python -m orrunfx.unified.layout
tests/data/unified/brick-layout``, then tell the threads that read bricks on the GPU (viewport, renderer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.unified import bricks as B
from orrunfx.unified import layout as LY

DATA = Path(__file__).resolve().parents[1] / "data" / "unified"
needs_native = pytest.mark.skipif(not native.has("brick_find"), reason="orrunfx_core (compiled core) not installed")


@pytest.fixture(scope="module")
def store():
    return B.open_store(DATA / LY.GOLDEN_STORE)


@pytest.fixture(scope="module")
def want():
    return dict(np.load(DATA / "brick-layout" / "expected.npz"))


def _check(got: dict, want: dict):
    assert set(got) == set(want), set(got) ^ set(want)
    for k in want:
        assert np.array_equal(np.asarray(got[k]), want[k]), k


def test_numpy_reader_matches_the_golden_vectors(store, want):
    _check(LY.golden(store, use_native=False), want)


@needs_native
def test_rust_reader_matches_the_golden_vectors(store, want):
    _check(LY.golden(store, use_native=True), want)


def test_the_walk_finds_what_the_sorted_keys_find(store, want):
    """The page-table walk and the old binary search over Morton keys name the same rows."""
    for lv, L in enumerate(store.levels):
        q = want[f"q{lv}"]
        old = L.find(q)
        row = want[f"row{lv}"].astype(np.int64)
        assert np.array_equal(np.where(row == int(LY.NONE), -1, row), old), lv
        # where absent, the walk stopped at a level that holds an ancestor
        miss = old < 0
        at = want[f"at{lv}"][miss]
        for m in np.unique(at):
            if m >= len(store.levels):
                continue
            sel = at == m
            assert (store.levels[m].find(q[miss][sel] >> (m - lv)) >= 0).all()


def test_edge_records_name_the_stored_cells(store, want):
    L0 = store.levels[0]
    rec = want["record"]
    ec = L0.edge_cell.astype(np.int64)
    assert np.array_equal(rec[:len(ec)], np.arange(len(ec)))
    cells = want["cells"][len(ec):]
    cid = cells[:, 0] * 512 + cells[:, 1]
    has = np.isin(cid, ec) & (cells[:, 0] >= 0) & (cells[:, 0] < len(L0))
    assert np.array_equal(rec[len(ec):] != LY.NONE, has)


def test_apron_is_the_numpy_apron(store, want):
    assert np.array_equal(want["apron0"], store.apron(0, use_native=False))


def test_warp_reader_matches_the_golden_vectors(store, want):
    wp = pytest.importorskip("warp")
    from orrunfx.unified import layout_warp as LW

    wp.init()
    g = LW.upload(LY.index(store, use_native=False), device="cpu")
    for lv in range(len(store.levels)):
        rows, at = LW.find(g, lv, want[f"q{lv}"], device="cpu")
        w = want[f"row{lv}"].astype(np.int64)
        assert np.array_equal(rows, np.where(w == int(LY.NONE), -1, w)), lv
        assert np.array_equal(at, want[f"at{lv}"]), lv
    rec = LW.edge_records(g, want["cells"], device="cpu")
    w = want["record"].astype(np.int64)
    assert np.array_equal(rec, np.where(w == int(LY.NONE), -1, w))


def test_the_index_refuses_orphans():
    c0 = np.array([[0, 0, 0], [9, 9, 9]], np.int32)
    c1 = np.array([[0, 0, 0]], np.int32)
    with pytest.raises(ValueError):
        LY.build_np([c0, c1], [0, 0, 0], [1, 1, 1], np.zeros(0, np.uint32))


def test_index_memory_is_small(store):
    ix = LY.index(store, use_native=False)
    n0 = len(store.levels[0])
    # child tables (32 B per brick above level 0) and edge slots: well under the 512 B of shape per brick
    assert ix.nbytes() / n0 < 64
