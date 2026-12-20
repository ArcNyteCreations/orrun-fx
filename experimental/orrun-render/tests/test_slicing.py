"""Film slice sizing (slang/slicing.py; Windows GPU timeout): no GPU needed, the GPU's time is a made-up cost map."""

from __future__ import annotations

import numpy as np
import pytest

from orrunrender.slang.slicing import BLOCK, CostMap

W, H = 614, 1024  # the grown-body film views (docs/plans/film-second-render-tdr.md)
NPIX = W * H


def _body_frame(sky_rows: int, ratio: float, frame_s: float = 2.3) -> np.ndarray:
    """Cumulative GPU seconds over the frame's pixels: sky rows on top, then a head and a body band ``ratio`` times
    dearer a pixel; one sample of the frame costs ``frame_s`` (MoonHome's 4080 on the grown woman)."""
    x, y = np.arange(NPIX) % W, np.arange(NPIX) // W
    rate = np.ones(NPIX)
    rate[(abs(x - W / 2) < W * 0.22) & (y > sky_rows)] = ratio
    rate[(abs(x - W / 2) < W * 0.06) & (y > sky_rows - 120) & (y <= sky_rows)] = ratio
    rate *= frame_s / rate.sum()
    return np.concatenate([[0.0], np.cumsum(rate)])


@pytest.mark.parametrize("sky_rows,ratio", [(60, 10), (200, 25), (400, 60)])
def test_no_slice_runs_long_when_cost_jumps_across_the_frame(sky_rows, ratio):
    """Cheap sky rows, then a body many times dearer a pixel: sized by the last slice, slices grew over the sky and
    the next one over the body ran ~3x the 0.5 s budget (1.47 s modelled, next to the 2 s timeout). Sized by the cost
    map, every slice stays well clear of it, on the first pass (nothing measured yet) and after."""
    cum = _body_frame(sky_rows, ratio)
    cm = CostMap(NPIX, 0.5, 1 << 17, 1 << 17)
    for _ in range(6):
        p0, worst, n = 0, 0.0, 0
        while p0 < NPIX:
            m = cm.next_slice(p0)
            assert m > 0 and (p0 + m == NPIX or m % BLOCK == 0)
            t = cum[p0 + m] - cum[p0]
            cm.record(p0, m, 1, t)
            worst, n, p0 = max(worst, t), n + 1, p0 + m
        assert worst < 1.0, (sky_rows, ratio, worst)
        assert n < 20  # and the GPU isn't starved by tiny slices
    assert cm.known() and abs(cm.frame_s() - 2.3) < 1e-6


def test_first_slice_is_the_first_guess_and_unmeasured_pixels_stay_under_it():
    cm = CostMap(NPIX, 0.5, 1 << 17, 1 << 17)
    assert cm.next_slice(0) == 1 << 17
    cm.record(0, 1 << 17, 1, 1.0e-3)  # very cheap sky: the budget would allow the whole frame
    assert cm.next_slice(1 << 17) == 1 << 17  # but no more unmeasured pixels than the first guess
    assert not cm.known()


def test_dear_pixels_go_under_the_floor_and_one_block_is_the_least():
    cm = CostMap(NPIX, 0.5, 1 << 17, 1 << 17)
    cm.record(0, NPIX, 1, 100.0)  # 100 s a sample: a floor-size slice would be ~21 s
    assert abs(cm.next_slice(0) - 0.5 / (100.0 / NPIX)) <= BLOCK  # about the budget's pixels
    tiny = CostMap(1000, 1.0e-9, 1 << 17, 100)
    assert tiny.next_slice(0) == BLOCK  # first guess rounded down to whole blocks
    tiny.record(0, BLOCK, 1, 1.0e-4)
    assert tiny.next_slice(0) == BLOCK
    assert tiny.next_slice(960) == 40  # the frame's last, partial block


def test_floor_keeps_slices_big_when_affordable():
    cm = CostMap(NPIX, 0.5, 1 << 17, 1 << 17)
    cm.record(0, NPIX, 1, 2.0)  # the floor's 131k pixels: 0.43 s, inside the budget anyway
    assert cm.next_slice(0) >= 1 << 17
    cm.record(0, NPIX, 1, 4.0)  # now 0.85 s: over the budget but under twice it, so the floor still holds
    assert cm.next_slice(0) == 1 << 17


def test_a_whole_frame_keeps_the_maps_shape():
    """Several samples a dispatch time the whole frame only: the map is rescaled to it, not flattened, so slices
    stay small over the dear pixels if the frame later needs slicing again."""
    cm = CostMap(1024, 0.5, 64, 512)
    cm.record(0, 512, 1, 0.1)
    cm.record(512, 512, 1, 0.3)
    cm.record(0, 1024, 4, 0.8)  # 4 samples: 0.2 s a frame, half the 0.4 s the map said
    assert np.isclose(cm.frame_s(), 0.2) and np.isclose(cm.rate[-1] / cm.rate[0], 3.0)
