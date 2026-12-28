# SPDX-License-Identifier: GPL-3.0-or-later
"""Fire glows the same everywhere it is drawn: the renderer (orrunrender.volume), the viewport and the fire gates."""

import pytest


def test_soot_glows_the_same_everywhere():
    volume = pytest.importorskip("orrunrender.volume")
    gate = pytest.importorskip("orrunfx.gas.fire_gate")
    assert gate.SOOT_K == volume.SOOT_K
    view = pytest.importorskip("orrunfx.app.vk.gas_volume")
    assert view.FIRE_EXPOSURE == volume.FIRE_EXPOSURE
