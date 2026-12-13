"""N2: the Owen-scrambled Sobol sampler stays stratified and decorrelated between pixels and uses."""

import numpy as np
import warp as wp

from orrunrender.render import SOBOL_DIRECTIONS, sample4, stream_seed


@wp.kernel
def _draw(pix: int, use: int, seed: int, dirs: wp.array(dtype=wp.uint32), out: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    out[i] = sample4(i, stream_seed(pix, seed, use), dirs)


def draw(n, pix=0, use=0, seed=0, device="cpu"):
    wp.init()
    out = wp.zeros(n, dtype=wp.vec4, device=device)
    wp.launch(_draw, dim=n, inputs=[pix, use, seed, wp.array(SOBOL_DIRECTIONS, dtype=wp.uint32, device=device), out],
              device=device)
    return out.numpy()


def test_unscrambled_sobol_matches_the_reference_sequence():
    def sob(i, d):
        r, b = 0, 0
        while i:
            if i & 1:
                r ^= int(SOBOL_DIRECTIONS[d * 32 + b])
            i, b = i >> 1, b + 1
        return r / 2**32
    # Sobol's dimensions 0 and 1 in index order (Joe-Kuo directions)
    assert [sob(i, 0) for i in range(8)] == [0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]
    assert [sob(i, 1) for i in range(8)] == [0, 0.5, 0.75, 0.25, 0.625, 0.125, 0.375, 0.875]


def test_samples_are_in_range_and_stratified(device):
    x = draw(256, pix=17, use=3, device=device)
    assert x.min() >= 0 and x.max() < 1
    # Sobol's first two dimensions are a (0, 2)-sequence: the first 256 points fill every 16 x 16 cell
    # exactly once, and Owen scrambling keeps that (camera jitter and BSDF directions use this pair)
    cells = (np.floor(x[:, 0] * 16) * 16 + np.floor(x[:, 1] * 16)).astype(int)
    assert len(np.unique(cells)) == 256
    for d in range(4):  # and every 1D projection is one point per 1/256 interval
        assert len(np.unique(np.floor(x[:, d] * 256))) == 256


def test_pixels_and_uses_are_decorrelated(device):
    a = draw(1024, pix=5, use=0, device=device)
    b = draw(1024, pix=6, use=0, device=device)
    c = draw(1024, pix=5, use=1, device=device)
    d = draw(1024, pix=5, use=0, seed=1, device=device)
    for other in (b, c, d):
        assert not np.allclose(a, other)
        r = np.corrcoef(a[:, 0], other[:, 0])[0, 1]
        assert abs(r) < 0.1
