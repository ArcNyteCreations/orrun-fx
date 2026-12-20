"""How big each sliced dispatch of a film frame is (Windows: the GPU timeout, TDR, resets the device when one
submission runs past ~2 s). A frame's cost varies a lot across its pixels (sky rows vs a skin-covered body), so a
slice is sized from a **cost map**, the GPU seconds a pixel-sample of each block of pixels took the last time it ran,
not from the slice before it: sizing by the last slice grew slices over cheap rows and then ran one of that size over
the dearest rows (grown-body film runs lost the device that way, docs/plans/film-second-render-tdr.md).

Pure Python (no GPU), so the sizing is tested on made-up cost maps."""

from __future__ import annotations

import math

import numpy as np

BLOCK = 64  # pixels a cost-map entry


class CostMap:
    """``npix`` pixels; ``budget``: GPU seconds a slice aims at; ``floor``: fewest pixels a slice (a big GPU starves on
    small slices) unless that many would be predicted past 2x the budget; ``first``: the first slice's pixels while
    nothing is measured. Blocks not yet measured are priced at the dearest rate measured so far, and a slice takes at
    most ``first`` unmeasured pixels: an unmeasured slice is never bigger than the first guess, however cheap the
    pixels before it were."""

    def __init__(self, npix: int, budget: float, floor: int, first: int):
        self.npix = int(npix)
        self.budget = float(budget)
        self.floor = max(1, int(floor))
        self.first = max(BLOCK, int(first) // BLOCK * BLOCK)
        self.rate = np.full(math.ceil(self.npix / BLOCK), np.nan)  # seconds a pixel-sample
        self.size = np.full(len(self.rate), float(BLOCK))
        self.size[-1] = self.npix - BLOCK * (len(self.rate) - 1)

    def known(self) -> bool:
        return bool(np.isfinite(self.rate).all())

    def frame_s(self) -> float:
        """Predicted GPU seconds of one sample of the whole frame (unmeasured blocks at the dearest rate)."""
        return float((self._priced() * self.size).sum())

    def _priced(self) -> np.ndarray:
        r = self.rate
        if not np.isfinite(r).any():
            return np.zeros_like(r)
        return np.where(np.isfinite(r), r, np.nanmax(r))

    def next_slice(self, p0: int) -> int:
        """Pixels of the slice that starts at pixel ``p0`` (a multiple of BLOCK)."""
        left = self.npix - p0
        if not np.isfinite(self.rate).any():
            return min(left, self.first)
        b0 = p0 // BLOCK
        cost = np.cumsum(self._priced()[b0:] * self.size[b0:])
        nb = int(np.searchsorted(cost, self.budget, side="right"))  # whole blocks within the budget
        fb = min(len(cost), math.ceil(self.floor / BLOCK))
        nb = max(nb, fb if cost[fb - 1] <= 2.0 * self.budget else 1)
        unmeasured = np.cumsum(~np.isfinite(self.rate[b0:]))
        nb = max(1, min(nb, int(np.searchsorted(unmeasured, self.first // BLOCK, side="right"))))
        return min(left, nb * BLOCK)

    def record(self, p0: int, m: int, n: int, seconds: float) -> None:
        """A slice of ``m`` pixels from ``p0`` at ``n`` samples took ``seconds`` on the GPU."""
        b0, b1 = p0 // BLOCK, math.ceil((p0 + m) / BLOCK)
        if b0 == 0 and b1 == len(self.rate) and self.known():  # a whole frame: keep the map's shape, rescale it
            self.rate *= max(seconds, 1.0e-7) / max(n, 1) / self.frame_s()
            return
        self.rate[b0:b1] = max(seconds, 1.0e-7) / (max(m, 1) * max(n, 1))
