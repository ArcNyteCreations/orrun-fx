# SPDX-License-Identifier: GPL-3.0-or-later
"""The shared Gamma glass material: every colour the GPU glass reads exists in both appearances and parses."""

from orrunfx.app import glass_tokens as g
from orrunfx.app import theme


def test_every_gpu_colour_is_a_token_in_both_appearances():
    light = dict(theme.TOKENS)
    light.update(theme.LIGHT_GLASS)
    for t in (theme.TOKENS, light):
        m = g.gpu_material(t)
        assert set(m) == set(g.GPU_COLOURS)
        assert all(0.0 <= x <= 1.0 for c in m.values() for x in c)


def test_rgba_forms():
    assert g.rgba("#ff0000") == (1.0, 0.0, 0.0, 1.0)
    assert g.rgba("rgba(255, 0, 0, 0.5)") == (1.0, 0.0, 0.0, 0.5)
    assert g.rgba("") == (0.0, 0.0, 0.0, 0.0)
    assert abs(g.linear("#808080")[0] - 0.2158) < 1e-3


def test_snap_to_device_pixels():
    assert g.snap(10.3, 1.5) == round(10.3 * 1.5) / 1.5
