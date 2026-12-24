# SPDX-License-Identifier: GPL-3.0-or-later
"""Climate as plain data: the seasons fall where they do on Earth, and plants live where they live."""

import numpy as np
import pytest

from orrunfx import climate as C
from orrunfx.plants.presets import preset, presets


def day(month, d=15):
    return ((month - 1) * 30.44 + d) / 365.25


def at(kind, **k):
    return C.here({"kind": kind, **k}, [0.0], [0.0])


def test_every_climate_is_sane():
    for name, c in C.KINDS.items():
        t = [C.warmth(c.warm, c.swing, c.latitude, m / 12) for m in range(12)]
        assert -45 < min(t) and max(t) < 42 and 0 <= c.wet <= 1, name


def test_day_length():
    assert abs(C.daylight(51.5, day(6, 21)) - 16.4) < 0.4 and abs(C.daylight(51.5, day(12, 21)) - 7.7) < 0.4  # London, sun's middle
    assert abs(C.daylight(0.0, 0.3) - 12) < 0.01 and C.daylight(75.0, day(6, 21)) == 24.0


def test_an_oak_through_the_year():
    oak, h = preset("oak"), at("temperate")
    s = {m: {k: float(v[0]) for k, v in C.season(oak, h, day(m)).items()} for m in range(1, 13)}
    assert s[1]["open"] < 0.05 and s[3]["open"] < 0.3 and s[6]["open"] > 0.95 and s[7]["turned"] == 0
    assert C.season(oak, h, day(11, 1))["turned"][0] > 0.5 > s[10]["turned"] > 0.05 and s[12]["left"] < 0.05
    south = C.season(oak, at("temperate", latitude=-50), day(1))
    assert south["open"][0] > 0.95 and south["left"][0] == 1.0  # January is summer there


def test_evergreens_and_the_tropics_keep_their_leaves():
    for name, kind in (("spruce", "boreal"), ("oak", "tropical")):
        for m in range(1, 13):
            s = C.season(preset(name), at(kind), day(m))
            assert s["left"][0] == 1.0 and s["open"][0] == 1.0, (name, m)


def test_plants_live_where_they_live():
    fit = lambda p, k: float(C.fits(preset(p), at(k))[0])  # noqa: E731
    assert fit("oak", "temperate") > 0.8 and fit("oak", "arctic") == 0 and fit("oak", "desert") == 0
    assert fit("spruce", "boreal") > 0.8 and fit("spruce", "tropical") == 0
    assert fit("coconut palm", "tropical") > 0.8 and fit("coconut palm", "temperate") == 0
    assert fit("acacia", "savanna") > 0.8
    for p in presets():
        shore = [C.here(k, [0.0], [0.0], to_water=[w]) for k in C.KINDS for w in (0.0, 900.0)]
        assert max(C.fits(preset(p), h)[0] for h in shore) > 0.5, f"{p} lives in no climate"


def test_height_makes_a_tree_line():
    h = C.here("temperate", np.zeros(4), np.zeros(4), height=np.array([0, 800, 1600, 3000.0]))
    f = C.fits(preset("oak"), h)
    assert f[0] > 0.8 and (np.diff(f) <= 0).all() and f[-1] == 0


def test_areas_blend():
    x = np.linspace(-100, 100, 41)
    h = C.here([{"climate": "temperate"}, {"climate": "desert", "at": [100, 0], "size": 100, "soft": 30}], x, 0 * x)
    assert h.wet[0] == 0.6 and h.wet[-1] == pytest.approx(0.06) and (np.diff(h.wet) <= 0).all()
    assert 0.06 < h.wet[20] < 0.6
    square = [{"climate": "temperate"}, {"climate": "boreal", "points": [[0, -10], [50, -10], [50, 10], [0, 10]]}]
    assert list(C.here(square, [25.0, 60.0], [0.0, 0.0]).warm) == [0.0, 10.0]


def test_snow_and_dry_grass():
    assert C.snow(at("boreal"), day(1))[0] > 0.9 and C.snow(at("boreal"), day(7))[0] == 0 and C.snow(at("tropical"), day(1))[0] == 0
    assert C.dryness(at("mediterranean"), day(8))[0] > 0.6 > 0.1 > C.dryness(at("mediterranean"), day(1))[0]


def test_alike_plants_share_a_state():
    rng = np.random.default_rng(1)
    h = C.here("temperate", np.zeros(5000), np.zeros(5000))
    states, which = C.groups(C.season(preset("oak"), h, day(10), early=rng.normal(0, 6, 5000)))
    assert 1 < len(states) < 40 and len(which) == 5000 and which.max() == len(states) - 1


def test_mistakes():
    with pytest.raises(ValueError, match="no climate called 'mild'"):
        C.climate("mild")
    with pytest.raises(ValueError, match="a climate has no heat"):
        C.climate({"heat": 1})


def test_hollows_gather_only_the_rain_there_is():
    """A flat desert stays dry; a river's bank is wet anywhere."""
    dry, wet = (C.here(k, [0.0, 0.0], [0.0, 0.0], wetness=[0.0, 1.0]).wet for k in ("desert", "temperate"))
    assert dry[1] < 0.15 and wet[1] > wet[0] + 0.1
    assert C.here("desert", [0.0, 0.0], [0.0, 0.0], to_water=[0.0, 100.0]).wet == pytest.approx([0.9, C.KINDS["desert"].wet])
