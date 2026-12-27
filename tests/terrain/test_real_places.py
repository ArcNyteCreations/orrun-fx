# SPDX-License-Identifier: GPL-3.0-or-later
"""Every landform beside a surveyed place of its kind: as high, and as steep and as level in the same shares, as land there is.

``real_places.json`` holds the survey's numbers (US Geological Survey, public domain), written by ``scripts/terrain/preset_sheet.py
--measure``. The Moon and Mars have no place in that survey."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from orrunfx.terrain import metrics
from orrunfx.terrain import presets as TP
from orrunfx.terrain.core import Terrain
from orrunfx_testing import assert_fast

REAL = json.loads((Path(__file__).parent / "real_places.json").read_text(encoding="utf-8"))
N = 257


def _ground(t):
    x0, _y0, x1, _y1 = t.extent()
    step = (x1 - x0) / (N - 1)
    k = round(x0 / step)
    got = t.raster(k, k, N, N, step, surface=False)
    return np.where(np.isfinite(got["water"]), got["water"], got["height"]), x1 - x0


def _half(t):
    """The land with half as many samples a side: all its shapes, in a quarter of the time."""
    w = t.world
    return Terrain({**w, "size": (int(w["size"]) - 1) // 2 + 1, "cell": 2.0 * float(w["cell"])}, t.macro_params, t.features, t.stages)


def test_every_landform_of_the_earth_has_its_place():
    assert set(REAL) == set(TP.names()) - {"moon", "mars_plain"}
    assert all(list(TP.PRESETS[n]["like"]) == REAL[n]["like"] for n in REAL)


@pytest.mark.parametrize("name", sorted(REAL))
def test_a_landform_is_as_steep_and_as_high_as_its_place(name):
    t = TP.preset(name)
    real, ours, first = REAL[name], metrics.shape_of(*_ground(_half(t))), metrics.shape_of(*_ground(t.draft()))
    said = f"{name}: ours {ours}, survey {real}"
    assert abs(ours["median"] - real["median"]) < 3.0 + 0.3 * real["median"], said
    assert abs(ours["p90"] - real["p90"]) < 4.0 + 0.25 * real["p90"], said
    assert 0.5 < ours["relief"] / real["relief"] < 2.0, said
    assert abs(ours["level"] - real["level"]) < 0.25, said
    _same_land(name, first, ours)


def _same_land(name, first, sharp):
    said = f"{name}: first look {first}, sharp {sharp}"
    assert 0.75 < first["relief"] / sharp["relief"] < 1.33, said
    assert abs(first["median"] - sharp["median"]) < 6.0 and abs(first["p90"] - sharp["p90"]) < 8.0, said


@pytest.mark.parametrize("name", ["hills", "alpine", "forest_floor", "monument_buttes"])  # these changed with every finer level once
def test_the_first_look_is_as_steep_and_as_high_as_the_sharp_land(name):
    t = TP.preset(name)
    (first, wide), (sharp, _wide) = _ground(t.draft()), _ground(t)
    _same_land(name, metrics.shape_of(first, wide), metrics.shape_of(sharp, wide))
    assert np.corrcoef(first.ravel(), sharp.ravel())[0, 1] > 0.9  # and its peaks and valleys are where they were


def test_the_first_look_at_a_land_is_there_in_about_a_second():
    _ground(TP.preset("hills").draft())  # what loads only once
    t0 = time.perf_counter()
    _ground(TP.preset("alpine", 77).draft())
    assert_fast(time.perf_counter() - t0, 1.5, "a mountain range's first look")
