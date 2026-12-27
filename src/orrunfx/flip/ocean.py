# SPDX-License-Identifier: GPL-3.0-or-later
"""Wind waves on open water (docs/LIQUID.md "Ocean").

``Ocean`` is a sum of small waves whose heights follow a measured sea's spectrum and whose phases are random:
- how much energy each frequency has: JONSWAP (Hasselmann et al. 1973) for wind over a fetch, times Kitaigorodskii's
  depth factor in shallow water (the TMA spectrum, Bouws et al. 1985);
- which way it runs: Hasselmann et al. 1980's cos^2s spreading (short waves run in every direction, long ones along
  the wind);
as collected for graphics by Horvath 2015 ("Empirical directional wave spectra for computer graphics", DigiPro), and
summed with FFTs after Tessendorf 2001. Water under the waves moves by linear wave theory, its depth counted from the
moving surface (Wheeler 1970). The waves are split over a few patches of different size, each repeating over its own
length, so that together they do not visibly repeat.

flip/patches.py joins a ``FlipCore`` to it: the sides and floors of its patches of full water move as the ocean does
there, water flows in and out through them, and near the sides the water is eased towards the ocean's, so waves made
inside die out there and do not come back.
"""

from __future__ import annotations

import math

import numpy as np

G = 9.81
GAMMA = 3.3  # JONSWAP's peak enhancement
CELLS = 8  # the shortest wave of a patch has this many table cells
RATIO = 4.1  # each patch is this much smaller than the one before
SPAN = 16.0  # the first patch in waves of the sea's peak: enough that its few long waves share the energy as the sea's do
LEVELS = 12  # depths the water's velocity is kept at
CATCH_UP = 0.15  # s: how fast a patch's level is brought back to the sea's
LAYER = 2  # cells of ocean water kept round a patch


def peak_frequency(wind: float, fetch: float) -> float:
    """rad/s: where a sea raised by ``wind`` [m/s, 10 m up] over ``fetch`` [m] has the most energy."""
    return 22.0 * (G * G / (wind * fetch)) ** (1.0 / 3.0)


def jonswap(w, wind: float, fetch: float, depth: float = 0.0, peak: float = GAMMA):
    """Energy density S(w) [m^2 s] of the height at frequency ``w`` [rad/s]; ``depth`` 0: deep water, else TMA. ``peak``: how
    much of it sits at the spectrum's peak (1: Pierson and Moskowitz's shape, a sea that has stopped growing)."""
    w = np.asarray(w, np.float64)
    wp = peak_frequency(wind, fetch)
    alpha = 0.076 * (wind * wind / (fetch * G)) ** 0.22
    safe = np.maximum(w, 1e-9)
    sigma = np.where(w <= wp, 0.07, 0.09)
    r = np.exp(-((w - wp) ** 2) / (2.0 * sigma**2 * wp * wp))
    s = alpha * G * G / safe**5 * np.exp(-1.25 * (wp / safe) ** 4) * peak**r
    if depth > 0:
        o = w * math.sqrt(depth / G)
        s = s * np.where(o <= 1.0, 0.5 * o * o, np.where(o < 2.0, 1.0 - 0.5 * (2.0 - o) ** 2, 1.0))
    return np.where(w > 0, s, 0.0)


def spreading(w, theta, wind: float, fetch: float, align: float = 1.0):
    """Share of a frequency's energy per radian at ``theta`` from the wind (its integral over the circle is 1). ``align``:
    1 as measured at sea, 0 every way alike, more: closer to the wind."""
    from scipy.special import gammaln

    wp = peak_frequency(wind, fetch)
    q = np.maximum(np.asarray(w, np.float64) / wp, 1e-6)
    s = np.where(q <= 1.0, 6.97 * q**4.06, 9.77 * q ** (-2.33 - 1.45 * (wind * wp / G - 1.17)))
    s = s * align
    ln_norm = (2 * s - 1) * math.log(2.0) - math.log(math.pi) + 2 * gammaln(s + 1) - gammaln(2 * s + 1)
    return np.exp(ln_norm + 2 * s * np.log(np.maximum(np.abs(np.cos(0.5 * np.asarray(theta))), 1e-300)))


def frequency(k, depth: float = 0.0):
    """rad/s of a wave of wavenumber ``k`` [rad/m] (gravity waves; ripples under 2 cm are left out)."""
    k = np.asarray(k, np.float64)
    return np.sqrt(G * k * (np.tanh(k * depth) if depth > 0 else 1.0))


def group_speed(k, depth: float = 0.0):
    """d(frequency)/dk."""
    k = np.maximum(np.asarray(k, np.float64), 1e-12)
    w = frequency(k, depth)
    if depth <= 0:
        return 0.5 * w / k
    kh = np.minimum(k * depth, 300.0)
    return 0.5 * w / k * (1.0 + 2.0 * kh / np.sinh(2.0 * kh))



class _Patch:
    """The waves with wavenumbers in [k0, k1) on an ``n`` x ``n`` grid over ``size`` metres."""

    def __init__(self, ocean: Ocean, size: float, k0: float, k1: float, rng):
        n = self.n = ocean.n
        self.size, self.k0 = float(size), float(k0)
        dk = 2.0 * math.pi / self.size
        m = np.fft.fftfreq(n) * n
        # each grid wave stands for all waves of its cell: the spectrum's mean over it (sub-samples), so that the
        # patch holds the sea's energy even where the spectrum peaks between two grid waves
        sub = (np.arange(8) + 0.5) / 8 - 0.5
        energy = np.zeros((n, n))
        for ax in sub:
            for ay in sub:
                kx, ky = np.meshgrid((m + ax) * dk, (m + ay) * dk, indexing="ij")
                k = np.hypot(kx, ky)
                w = frequency(k, ocean.depth)
                s = (jonswap(w, ocean.wind, ocean.fetch, ocean.depth, ocean.peak) * group_speed(k, ocean.depth) / np.maximum(k, 1e-9)
                     * spreading(w, np.arctan2(ky, kx) - ocean.angle, ocean.wind, ocean.fetch, ocean.align))
                s = np.where(kx * math.cos(ocean.angle) + ky * math.sin(ocean.angle) < 0, ocean.against * s, s)
                energy += np.where((k >= k0) & (k < k1), s, 0.0) * dk * dk / len(sub) ** 2
        energy[0, 0] = 0.0
        self.kx, self.ky = np.meshgrid(m * dk, m * dk, indexing="ij")
        self.k = np.hypot(self.kx, self.ky)
        self.w = frequency(self.k, ocean.depth)
        amp = np.sqrt(2.0 * energy)  # of cos(k x - w t + phase): its mean square is the cell's energy
        self.h0 = amp * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, (n, n)))
        # what a real field needs of the grid waves: only those that hold energy, up to column ``c``, and each one's
        # mirror image, conjugate (the transform back makes the other half itself)
        self.c = c = min(int(np.ceil(k1 / dk)) + 2, n // 2)
        self._half = self.h0[:, :c].astype(np.complex64)
        self._mirror = np.conj(np.roll(self.h0[::-1, ::-1], 1, (0, 1)))[:, :c].astype(np.complex64)

    def modes(self, t: float) -> np.ndarray:
        return self.h0 * np.exp(-1j * self.w * t)

    def field(self, modes: np.ndarray) -> np.ndarray:
        """Real part of the sum of ``modes`` exp(i k x) on the grid (x = i size / n)."""
        mirror = np.conj(np.roll(modes[::-1, ::-1], 1, (0, 1)))
        return self._sum((0.5 * (modes + mirror))[:, : self.c].astype(np.complex64))

    def parts(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The waves at ``t`` as real fields' modes, columns up to ``c``: (what a factor that is the same for a wave and
        its mirror image goes on, what one of opposite sign goes on)."""
        turn = np.exp(-1j * self.w[:, : self.c] * t).astype(np.complex64)
        a, b = 0.5 * self._half * turn, 0.5 * self._mirror * np.conj(turn)
        return a + b, a - b

    def _sum(self, half: np.ndarray) -> np.ndarray:
        """The real fields (.., n, n) of modes (.., n, c)."""
        from scipy.fft import ifft, irfft

        return irfft(ifft(half, axis=-2, norm="forward", workers=-1), n=self.n, axis=-1, norm="forward", workers=-1)

    def height(self, even: np.ndarray, chop: float) -> np.ndarray:
        """The surface over the grid, from ``parts``' first. ``chop``: crests sharper and troughs flatter, as water moving
        to and fro under them makes them: Stokes' second order at 1, (h |k|h - D . grad h) / 2 with D the sideways motion
        (its mean is 0, so the sea's level stays)."""
        if not chop:
            return self._sum(even)
        kx, ky, k = (a[:, : self.c].astype(np.float32) for a in (self.kx, self.ky, np.maximum(self.k, 1e-12)))
        h, hk, dx, dy, hx, hy = self._sum(np.stack([even, even * k, *(1j * even * a for a in (kx / k, ky / k, kx, ky))]))
        return h + 0.5 * chop * (h * hk - dx * hx - dy * hy)


class Ocean:
    """The sea a ``wind`` [m/s, 10 m up] blowing towards ``direction`` [degrees from +x] raises over ``fetch`` [m] of
    water ``depth`` metres deep (0: deep). Waves shorter than ``shortest`` [m] are left out. ``seed`` picks the
    phases; ``height`` scales every wave. ``chop`` sharpens the crests (_Patch.height; 1 as at sea, 0 round as sines),
    ``align`` and ``peak`` are spreading's and jonswap's, ``against`` is the share kept of waves running into the wind."""

    def __init__(self, wind: float = 10.0, fetch: float = 50_000.0, direction: float = 0.0, depth: float = 0.0,
                 shortest: float = 1.0, seed: int = 0, n: int = 256, max_patches: int = 3, height: float = 1.0,
                 chop: float = 0.0, align: float = 1.0, against: float = 1.0, peak: float = GAMMA):
        for name, v in (("wind", wind), ("fetch", fetch), ("shortest", shortest)):
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"ocean: {name} must be more than 0")
        self.wind, self.fetch, self.depth = float(wind), float(fetch), max(float(depth), 0.0)
        self.angle, self.n, self.height = math.radians(direction), int(n), float(height)
        self.chop, self.align, self.against, self.peak = float(chop), float(align), float(against), float(peak)
        wp = peak_frequency(self.wind, self.fetch)
        k = np.geomspace(1e-5, 1e4, 20000)
        self.k_peak = float(np.interp(wp, frequency(k, self.depth), k))
        self.shortest = float(shortest)
        k_end = 2.0 * math.pi / self.shortest
        rng = np.random.default_rng(int(seed))
        self.patches: list[_Patch] = []
        size, k0 = SPAN * 2.0 * math.pi / self.k_peak, 0.0
        for _ in range(max_patches):
            k1 = min(2.0 * math.pi * self.n / (CELLS * size), k_end)
            if k1 <= k0:
                break
            self.patches.append(_Patch(self, size, k0, k1, rng))
            if self.height != 1.0:
                self.patches[-1].h0 *= self.height
            k0, size = k1, size / RATIO
        self.k_max = k0  # the shortest wave kept

    def wave_height(self) -> float:
        """Significant wave height [m] of the waves kept (four times the height's standard deviation)."""
        return 4.0 * math.sqrt(sum(float((np.abs(p.h0) ** 2).sum()) / 2.0 for p in self.patches))

    def tables(self, t: float, deep: float) -> tuple[np.ndarray, np.ndarray]:
        """Per patch: the heights (patches, n, n) and the velocities (patches, LEVELS, n, n, 3) at depths deep (l / (LEVELS - 1))^2 under
        the moving surface."""
        eta = np.empty((len(self.patches), self.n, self.n), np.float32)
        vel = np.zeros((len(self.patches), LEVELS, self.n, self.n, 3), np.float32)
        for i, p in enumerate(self.patches):
            even, odd = p.parts(t)
            kx, ky, k, w = (a[:, : p.c] for a in (p.kx, p.ky, p.k, p.w))
            unit = w / np.maximum(k, 1e-12)
            ways = np.stack([(unit * kx).astype(np.float32) * odd, (unit * ky).astype(np.float32) * odd,
                             -1j * w.astype(np.float32) * odd])
            depths = [deep * (lv / (LEVELS - 1)) ** 2 for lv in range(LEVELS)]
            depths = [z for z in depths if p.k0 * z <= 9.0]  # (under it the longest wave is down to 1/8000)
            left = np.array([(a, a, u) for a, u in (self._decay(k, z) for z in depths)], np.float32)
            np.stack(list(np.moveaxis(p._sum(left * ways), 1, 0)), -1, out=vel[i, : len(depths)])
            eta[i] = p.height(even, self.chop)
        return eta, vel

    def smooth(self, t: float):
        """height(xy) at ``t``, read from the tables with cubics (the solver reads them with straight lines)."""
        from scipy.ndimage import map_coordinates, spline_filter

        tables = [spline_filter(p.height(p.parts(t)[0], self.chop).astype(np.float64), 3, mode="grid-wrap") for p in self.patches]

        def height(xy):
            xy = np.asarray(xy, np.float64)
            out = np.zeros(len(xy))
            for p, h in zip(self.patches, tables, strict=True):
                out += map_coordinates(h, (xy * (p.n / p.size)).T % p.n, order=3, mode="grid-wrap", prefilter=False)
            return out

        return height

    def _decay(self, k, z):
        """How much of a wave's surface motion is left ``z`` under the surface: along it, and up and down."""
        if self.depth <= 0:
            e = np.exp(-k * z)
            return e, e
        h = self.depth
        z = min(z, h)
        kh = np.maximum(k * h, 1e-9)
        den = 1.0 - np.exp(-2.0 * kh)
        a, b = np.exp(-k * z), np.exp(-k * (2.0 * h - z))
        return (a + b) / den, (a - b) / den

    # -- at any place, every wave summed (exact; for tests, seeding and single points) ------------------------------
    def height_at(self, xy, t: float) -> np.ndarray:
        """Height [m] over still water at (m, 2) places."""
        out = np.zeros(len(np.asarray(xy).reshape(-1, 2)))
        for p in self.patches:
            m = p.modes(t)
            if not self.chop:
                out += self._sum(p, xy, m)[0]
                continue
            k = np.maximum(p.k, 1e-12)
            h, hk, dx, dy, hx, hy = self._sum(p, xy, m, m * k, *(1j * m * a for a in (p.kx / k, p.ky / k, p.kx, p.ky)))
            out += h + 0.5 * self.chop * (h * hk - dx * hx - dy * hy)
        return out

    def velocity_at(self, xyz, t: float) -> np.ndarray:
        """(m, 3) velocity of the water at places ``xyz`` (z from still water; over the surface: the surface's)."""
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        eta = self.height_at(xyz[:, :2], t)
        z = self.under(eta, xyz[:, 2])
        out = np.zeros((len(xyz), 3))
        for p in self.patches:
            use = np.abs(p.h0) > 0
            kx, ky, k, m = p.kx[use], p.ky[use], p.k[use], (p.modes(t) * p.w)[use]
            for a in range(0, len(xyz), 512):
                q, zz = xyz[a : a + 512], z[a : a + 512]
                e = np.exp(1j * (q[:, :1] * kx + q[:, 1:2] * ky)) * m
                if self.depth <= 0:
                    along = up = np.exp(-k * zz[:, None])
                else:
                    den = 1.0 - np.exp(-2.0 * k * self.depth)
                    aa, bb = np.exp(-k * zz[:, None]), np.exp(-k * (2.0 * self.depth - zz[:, None]))
                    along, up = (aa + bb) / den, (aa - bb) / den
                out[a : a + 512, 0] += (e * along * kx / k).real.sum(1)
                out[a : a + 512, 1] += (e * along * ky / k).real.sum(1)
                out[a : a + 512, 2] += (-1j * e * up).real.sum(1)
        return out

    def under(self, eta, z):
        """Depth under the moving surface that linear theory's still water has at height ``z`` (Wheeler)."""
        d = np.maximum(np.asarray(eta) - np.asarray(z), 0.0)
        if self.depth > 0:
            d = d * self.depth / np.maximum(self.depth + eta, 0.1 * self.depth)
            d = np.minimum(d, self.depth)
        return d

    @staticmethod
    def _sum(p, xy, *modes):
        """Real part of the sums of patch ``p``'s ``modes`` at places."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        use = np.abs(p.h0) > 0
        ms = np.stack([m[use] for m in modes], 1)
        kx, ky = p.kx[use], p.ky[use]
        out = np.empty((len(modes), len(xy)))
        for a in range(0, len(xy), 1024):
            q = xy[a : a + 1024]
            out[:, a : a + 1024] = (np.exp(1j * (q[:, :1] * kx + q[:, 1:] * ky)) @ ms).real.T
        return out


def in_chunks(tank, rec, kernel: str, count: int) -> None:
    """Record ``kernel`` of ``tank`` (flip/patches.py Patches) over ``count`` items, a bounded number to a dispatch."""
    from .core import CHUNK

    for off in range(0, count, CHUNK):
        rec.dispatch(tank.k[kernel], min(CHUNK, count - off), tank.core._push(0.0, off), barrier=off + CHUNK >= count)


def sampler(ocean: Ocean, t: float, deep: float, tables=None):
    """The sea at ``t`` read from the tables, as the shader does: at(places from still water) is the velocity
    there, at(places, True) the surface's height."""
    tables = ocean.tables(t, deep) if tables is None else tables

    def corners(p, xy):
        q = xy / p.size
        q = (q - np.floor(q)) * p.n
        i = np.floor(q).astype(int)
        f = q - i
        i %= p.n
        j = (i + 1) % p.n
        for a, wa in ((i[:, 0], 1 - f[:, 0]), (j[:, 0], f[:, 0])):
            for b, wb in ((i[:, 1], 1 - f[:, 1]), (j[:, 1], f[:, 1])):
                yield a, b, wa * wb

    def height(x):
        eta = np.zeros(len(x))
        for p, h in zip(ocean.patches, tables[0], strict=True):
            for a, b, w in corners(p, x[:, :2]):
                eta += w * h[a, b]
        return eta

    def at(x, top: bool = False):
        x = np.asarray(x, np.float64)
        eta = height(x)
        if top:
            return eta
        lv = np.sqrt(np.minimum(ocean.under(eta, x[:, 2]) / deep, 1.0)) * (LEVELS - 1)
        l0 = np.minimum(lv.astype(int), LEVELS - 2)
        f = np.clip((lv**2 - l0**2) / (2 * l0 + 1), 0.0, 1.0)
        out = np.zeros((len(x), 3))
        for p, v in zip(ocean.patches, tables[1], strict=True):
            for a, b, w in corners(p, x[:, :2]):
                out += w[:, None] * ((1 - f)[:, None] * v[l0, a, b] + f[:, None] * v[l0 + 1, a, b])
        return out

    return at
