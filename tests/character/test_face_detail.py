# SPDX-License-Identifier: GPL-3.0-or-later
"""Grown-face skin detail (docs/plans/skin-detail-grown.md): hands untouched, the face's melanin/blood spread at 1-7 mm
inside the scan heads' band, no vellus on fingers."""

from __future__ import annotations

import json
from importlib import resources

import numpy as np
import pytest

from orrunfx.character import skin_maps as SM
from orrunfx.character.fit import face_detail as F
from orrunfx.character.regions import REGIONS
from splatchar.family.skin_optics import Skin


def _w(n, **on):
    w = {k: np.zeros(n) for k in REGIONS}
    for k, v in on.items():
        w[k] = np.full(n, float(v))
    return w


def test_hand_values_ignore_the_face_terms(monkeypatch):
    p = F.patch(size_mm=10.0, spacing_mm=1.0)
    w = _w(len(p), hand=1.0, sun=1.0)
    a = SM.values_at(Skin(), w, p, 3, 0.0, 0.3)
    for k in [k for k in SM.REGION_LOOK if k.startswith("face.")]:
        monkeypatch.setitem(SM.REGION_LOOK, k, 5.0)
    b = SM.values_at(Skin(), w, p, 3, 0.0, 0.3)
    assert np.array_equal(a.base, b.base) and np.array_equal(a.marked, b.marked)


def test_face_replaces_the_hand_fine_octave():
    p = F.patch(size_mm=10.0, spacing_mm=1.0)
    hand = SM.values_at(Skin(), _w(len(p), hand=1.0), p, 3, 0.0, 0.0)
    face = SM.values_at(Skin(), _w(len(p), face=1.0), p, 3, 0.0, 0.0)
    assert not np.allclose(hand.column("blood", False), face.column("blood", False))


def _scans():
    f = resources.files("orrunfx.character").joinpath("data/fitted/face_detail_scans.json")
    return json.loads(f.read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", ["ln_melanin", "ln_blood"])
def test_grown_forehead_inside_scan_band(key):
    """Semivariance at 1.2-5.6 mm of the generated face patch inside the three heads' forehead band (+-30 %)."""
    band = _scans()["result"]["forehead_band"][key]  # {"min": [...], "max": [...]} per bin
    g = F.grown_vario("face")[key]
    for i in range(2, F.FINE_BINS):
        assert 0.7 * band["min"][i] <= g[i] <= 1.3 * band["max"][i], (key, i, g[i], band["min"][i], band["max"][i])
