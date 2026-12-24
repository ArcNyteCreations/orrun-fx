# SPDX-License-Identifier: GPL-3.0-or-later
"""People made by age wear the creator's skin (character/person_skin.py)."""

from pathlib import Path

import numpy as np
import pytest
from orrunfx.character import person as P
from orrunfx.character import person_skin as PS
from orrunfx.character import skin_optics as SO
from orrunfx.character.scan_skin import srgb_to_lab


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    """A person's baked skin store, coarse, and where the parts of the face are."""
    from orrunfx.character.body_look import BodyLook

    kept = {}
    wear = PS.wear
    with pytest.MonkeyPatch.context() as m:
        m.setattr(PS, "wear", lambda st, src, *a, **k: (kept.update(src=src), wear(st, src, *a, **k)))
        package, _r = P.build("Ana", P.Spec(age=28, tone=0.3), tmp_path_factory.mktemp("people"), skin_mm=4.0)
    look = BodyLook(Path(package).parent / "look")
    return kept["src"], look.stores()[0]


def test_the_store_carries_our_skin(baked):
    _src, st = baked
    assert {"skin_epi", "skin_derm", "roughmetal", "pores", "relief"} <= set(st.tile_channels)
    pores = st.tile_channels["pores"]
    assert pores.scale[1] * 255 + pores.offset[1] == pytest.approx(0.6)  # holes at their real width fit
    assert not len(st.hair_cov[0])  # moles are not taken for stubble


@pytest.mark.parametrize("tone", [0.1, 0.5, 0.95])
def test_lips_are_redder_than_the_face(baked, tone):
    src, _st = baked
    c = PS.colours(src, PS.recipe(tone, 28))
    lab = srgb_to_lab(c)
    lips, brow = src.masks["lips"] > 0.9, src.masks["brow"] > 0.8
    assert np.median(lab[lips, 1]) > np.median(lab[brow, 1]) + 4


def test_tone_goes_from_pale_to_dark_and_children_have_faint_pores():
    light = [SO.lab(PS.R.layer_skin(PS.recipe(t, 28).base("tone")))[0] for t in (0.0, 0.3, 0.6, 1.0)]
    assert light == sorted(light, reverse=True)
    assert np.interp(6, *PS.PORES) < 0.5 < np.interp(20, *PS.PORES)
