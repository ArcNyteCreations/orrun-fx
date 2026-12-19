"""The look gate's texture statistics tell the things apart the judges keep naming (bench/look_gate.py)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from orrunrender.bench import look_gate as LG  # noqa: E402


def _img(f):
    y, x = np.mgrid[0:256, 0:256] / 256.0
    v = np.clip(f(x, y), 0.0, 1.0)
    return np.stack([v, 0.8 * v, 0.7 * v], -1)


def test_identical_crops_match():
    rng = np.random.default_rng(1)
    a = _img(lambda x, y: 0.5 + 0.1 * rng.standard_normal(x.shape))
    c = LG.compare(LG.measure(a), LG.measure(a))
    assert c["bands"] < 1e-9 and c["orient"] < 1e-9 and abs(c["slope"]) < 1e-9


def test_stripes_are_coherent_and_noise_is_not():
    rng = np.random.default_rng(2)
    stripes = LG.measure(_img(lambda x, y: 0.5 + 0.3 * np.sin(2 * np.pi * 20 * x)))
    noise = LG.measure(_img(lambda x, y: 0.5 + 0.1 * rng.standard_normal(x.shape)))
    assert stripes["orientation"]["coherence"] > 0.8
    assert noise["orientation"]["coherence"] < 0.5
    # the stripes' gradients point along x: the histogram peaks at 0 / 180 degrees
    h = stripes["orientation"]["hist"]
    assert h[0] + h[-1] > 0.8


def test_a_regular_pattern_puts_its_power_in_one_band():
    stripes = LG.measure(_img(lambda x, y: 0.5 + 0.3 * np.sin(2 * np.pi * 20 * x)))
    s = stripes["spectrum"]["share"]
    assert s.max() > 0.8  # 20 cycles over the crop: all in the 16-32 band
    assert int(np.argmax(s)) == 3


def test_blotchy_colour_shows_in_the_coarse_scales():
    rng = np.random.default_rng(3)
    from scipy.ndimage import gaussian_filter

    blot = gaussian_filter(rng.standard_normal((256, 256)), 20)
    blot /= blot.std()
    flat = _img(lambda x, y: np.full_like(x, 0.6))
    mott = flat.copy()
    mott[..., 1] = np.clip(mott[..., 1] - 0.04 * blot, 0, 1)  # less green: redder patches
    c = LG.compare(LG.measure(mott), LG.measure(flat + 1e-3 * rng.standard_normal(flat.shape)))
    assert c["chroma_a"][-1] > 3.0  # far blotchier than the flat crop at the coarsest scale
