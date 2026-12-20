"""The colour CPU patch and the fine mottle fit (docs/plans/hand-relief-mottle.md): no render, no download."""

import json
from importlib import resources

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("splatchar")

from orrunrender.bench import relief_fit as RF  # noqa: E402
from orrunrender.bench import skin_patch as SP  # noqa: E402


def _stored():
    f = resources.files("orrunfx.character") / "data" / "fitted" / "mottle_photo.json"
    return json.loads(f.read_text())["result"]


def test_chroma_split_ignores_the_light_and_shading():
    """A light's colour and brightness, and shading that follows the luminance, leave the skin's own colour
    spread unchanged; a real colour blotch shows."""
    rng = np.random.default_rng(1)
    shade = 0.5 + 0.3 * np.sin(np.linspace(0, 12, 256))[None, :] * np.ones((256, 1))
    base = np.array([0.6, 0.4, 0.3])
    lin = shade[..., None] * base
    flat = SP.chroma_split(np.clip(lin, 0, 1) ** (1 / 2.2))
    tinted = SP.chroma_split(np.clip(lin * [1.0, 0.9, 0.7] * 1.3, 0, 1) ** (1 / 2.2))
    blot = lin * (1 + 0.1 * rng.standard_normal((256, 256, 1)) * [1.0, 0.0, -1.0])
    blotchy = SP.chroma_split(np.clip(blot, 0, 1) ** (1 / 2.2), scales=(1,))
    assert max(flat[32]) < 0.3 and max(tinted[32]) < 0.3
    assert min(blotchy[1]) > 3.0


def test_fine_mottle_brings_the_back_of_hand_to_the_photo():
    """With the fitted fine octave the patch's own colour spread is inside the back-of-hand photo crops' range
    (stored, so CI needs no download); without it the patch is several times too even."""
    tg = _stored()
    kind = RF.KINDS["back_of_hand"]
    got = SP.patch_chroma(kind, seeds=(1, 2), azimuths=(0.0, 90.0))
    off = SP.patch_chroma(kind, {k: 0.0 for k in SP.MOTTLE_KEYS}, seeds=(1, 2), azimuths=(0.0, 90.0))
    for k, v in got.items():
        assert tg[f"photo_{k}_min"] <= v <= tg[f"photo_{k}_max"], (k, v, tg)
        assert off[k] < 0.5 * tg[f"photo_{k}_min"], (k, off[k])
