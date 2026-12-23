# SPDX-License-Identifier: GPL-3.0-or-later
"""Wind waves on open water (docs/LIQUID.md "Ocean"), and the water of a tank cut out of them.

``Ocean`` is a sum of small waves whose heights follow a measured sea's spectrum and whose phases are random:
- how much energy each frequency has: JONSWAP (Hasselmann et al. 1973) for wind over a fetch, times Kitaigorodskii's
  depth factor in shallow water (the TMA spectrum, Bouws et al. 1985);
- which way it runs: Hasselmann et al. 1980's cos^2s spreading (short waves run in every direction, long ones along
  the wind);
as collected for graphics by Horvath 2015 ("Empirical directional wave spectra for computer graphics", DigiPro), and
summed with FFTs after Tessendorf 2001. Water under the waves moves by linear wave theory, its depth counted from the
moving surface (Wheeler 1970). The waves are split over a few patches of different size, each repeating over its own
length, so that together they do not visibly repeat.

``OceanTank`` joins a ``FlipCore`` to it: the tank's sides and floor move as the ocean does there, water flows in and
out through them, and near the sides the tank's water is eased towards the ocean's, so waves made inside die out
there and do not come back.
"""

from __future__ import annotations

import math
import struct

import numpy as np

G = 9.81
GAMMA = 3.3  # JONSWAP's peak enhancement
CELLS = 8  # the shortest wave of a patch has this many table cells
RATIO = 4.1  # each patch is this much smaller than the one before
SPAN = 16.0  # the first patch in waves of the sea's peak: enough that its few long waves share the energy as the sea's do
LEVELS = 12  # depths the water's velocity is kept at
ENTRIES = ("fo_tick", "fo_spare", "fo_want", "fo_place", "fo_fill")
CATCH_UP = 0.15  # s: how fast a tank's level is brought back to the sea's
LAYER = 2  # cells of ocean water kept round the tank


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
    ``align`` and ``peak`` are spreading's and jonswap's, ``against`` is the share kept of waves running into the wind.
    ``as_saved``: the tables to the last digit as files from before scene format 29 had them (slower)."""

    def __init__(self, wind: float = 10.0, fetch: float = 50_000.0, direction: float = 0.0, depth: float = 0.0,
                 shortest: float = 1.0, seed: int = 0, n: int = 256, max_patches: int = 3, height: float = 1.0,
                 chop: float = 0.0, align: float = 1.0, against: float = 1.0, peak: float = GAMMA,
                 as_saved: bool = False):
        for name, v in (("wind", wind), ("fetch", fetch), ("shortest", shortest)):
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"ocean: {name} must be more than 0")
        self.wind, self.fetch, self.depth = float(wind), float(fetch), max(float(depth), 0.0)
        self.angle, self.n, self.height = math.radians(direction), int(n), float(height)
        self.as_saved = bool(as_saved)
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
        if self.as_saved:
            return self._tables_as_saved(t, deep)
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

    def _tables_as_saved(self, t: float, deep: float) -> tuple[np.ndarray, np.ndarray]:
        """``tables`` in the order of sums older files were made with: the last digits of a sum depend on it, and a splash
        grows out of them. Do not tidy."""
        from scipy.fft import ifft2

        def real(m):
            return 0.5 * (m + np.conj(np.roll(m[::-1, ::-1], 1, (0, 1))))

        def fields(a, b=None):  # one in the real part, the other in the imaginary
            out = ifft2((real(a) if b is None else real(a) + 1j * real(b)).astype(np.complex64), norm="forward", workers=-1)
            return out.real, out.imag

        etas, vels = [], []
        for p in self.patches:
            h = p.modes(t)
            inv = np.where(p.k > 0, 1.0 / np.maximum(p.k, 1e-12), 0.0)
            vel = np.zeros((LEVELS, p.n, p.n, 3), np.float32)
            m = h * p.w
            for lv in range(LEVELS):
                z = deep * (lv / (LEVELS - 1)) ** 2
                if p.k0 * z > 9.0:
                    break
                along, up = self._decay(p.k, z)
                vel[lv, ..., 0], vel[lv, ..., 1] = fields(m * along * p.kx * inv, m * along * p.ky * inv)
                rise = -1j * m * up
                if lv == 0:
                    vel[lv, ..., 2], eta = fields(rise, h)
                else:
                    vel[lv, ..., 2] = fields(rise)[0]
            etas.append(np.ascontiguousarray(eta, np.float32))
            vels.append(vel)
        return np.stack(etas), np.stack(vels)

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


def tank_bounds(lo, hi, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """The tank on whole cells of ``dx`` (its sides and floor; hi z is still water's height, kept as given)."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    a = np.round(lo / dx) * dx
    b = np.maximum(np.round(hi / dx) * dx, a + 8 * dx)
    b[2] = max(hi[2], a[2] + 4 * dx)
    return a, b


def seed_tank(ocean: Ocean, lo, hi, dx: float, seed: int = 0, time: float = 0.0) -> tuple[np.ndarray, np.ndarray, int]:
    """Particles (places, velocities) of the ocean's water inside the tank ``lo`` .. ``hi`` (tank_bounds; hi z: still
    water) at ``time``, eight a cell, then spare ones for the water that flows in later; and how many are water."""
    from .gates import seed_box

    lo, hi = tank_bounds(lo, hi, dx)
    wave = ocean.wave_height()
    top = lo[2] + math.ceil((hi[2] + 1.5 * wave - lo[2]) / dx) * dx  # (whole cells: no gap at the floor)
    x = seed_box(lo, (hi[0], hi[1], top), dx / 2, seed)
    # the height over the tank's columns, then linear between them (a wave kept is several cells long)
    from scipy.interpolate import RegularGridInterpolator

    gx, gy = (np.linspace(lo[a], hi[a], round((hi[a] - lo[a]) / dx) + 1) for a in range(2))
    place = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    eta = RegularGridInterpolator((gx, gy), ocean.height_at(place, time).reshape(len(gx), len(gy)))
    x = x[x[:, 2] < hi[2] + eta(np.clip(x[:, :2], lo[:2], hi[:2]))]
    y = x - (0.0, 0.0, hi[2])
    v = np.empty_like(y)
    q = OceanTank.sampler(ocean, time, max(hi[2] - lo[2], dx))
    v[:] = q(y)
    area = float(np.prod(hi[:2] - lo[:2]))
    n_layer = 8 * len(layer_cells(lo, hi, dx, np.zeros(3), wave))
    room = math.ceil(n_layer + 8.0 * area * 0.5 * wave / dx**3 + 0.02 * len(x)) + 64
    park = np.tile((lo[0] + dx, lo[1] + dx, lo[2] + dx), (room, 1))
    return (np.concatenate([x, park]).astype(np.float32),
            np.concatenate([v, np.zeros((room, 3))]).astype(np.float32), len(x))


def layer_cells(lo, hi, dx: float, origin, wave: float) -> np.ndarray:
    """(m, 3) cells, counted from ``origin``, of the layer round the tank's sides and under its floor, up to the
    highest crest."""
    a = np.round((np.asarray(lo) - origin) / dx).astype(int)
    b = np.round((np.asarray(hi) - origin) / dx).astype(int)
    top = math.ceil((hi[2] + 1.5 * wave - origin[2]) / dx) + 1
    c = np.stack(np.meshgrid(*[np.arange(p, q) for p, q in ((a[0] - LAYER, b[0] + LAYER), (a[1] - LAYER, b[1] + LAYER),
                                                            (a[2] - LAYER, top))], indexing="ij"), -1).reshape(-1, 3)
    inside = (c[:, 0] >= a[0]) & (c[:, 0] < b[0]) & (c[:, 1] >= a[1]) & (c[:, 1] < b[1]) & (c[:, 2] >= a[2])
    return c[~inside]


def in_chunks(tank, rec, kernel: str, count: int) -> None:
    """Record ``kernel`` of ``tank`` (an OceanTank or Patches) over ``count`` items, a bounded number to a dispatch."""
    from .core import CHUNK

    for off in range(0, count, CHUNK):
        rec.dispatch(tank.k[kernel], min(CHUNK, count - off), tank.core._push(0.0, off), barrier=off + CHUNK >= count)


class OceanTank:
    """Joins ``core`` (particles from seed_tank, ``water`` of them wet) to ``ocean`` round the tank ``lo`` .. ``hi``.
    ``ease``: share of the tank's smaller side, at each side, over which its water is eased to the ocean's."""

    def __init__(self, core, ocean: Ocean, lo, hi, water: int, ease: float = 0.15, time: float = 0.0):
        from ..simkit.prims import Kernels, Scan, buffer

        self.core, self.ocean, self.water = core, ocean, int(water)
        dx, dev = core.dx, core.dev
        self.lo, self.hi = tank_bounds(lo, hi, dx)
        self.deep = float(self.hi[2] - self.lo[2]) + LAYER * dx
        self.t0 = float(time)
        side = float(np.min(self.hi[:2] - self.lo[:2]))
        self.width = max(ease * side, 2 * dx)
        # a wave as long as the eased band is wide is mostly gone once it has crossed it
        self.rate = 4.0 * math.sqrt(G / self.width)
        cells = layer_cells(self.lo, self.hi, dx, core.origin, ocean.wave_height()).astype(np.int32)
        self.places = 8 * len(cells)
        self.k = Kernels.get(core.rp, "flip.slang", ENTRIES)
        p, n = len(ocean.patches), ocean.n
        self.bufs = {name: buffer(dev, 4 * m) for name, m in (
            ("eta", p * n * n), ("vel", p * LEVELS * n * n * 3), ("spare", core.n), ("spare_sum", core.n),
            ("want", self.places), ("want_sum", self.places), ("place", self.places), ("cells", 3 * len(cells)),
            ("count", 4))}
        self.bufs["cells"].copy_from_numpy(cells.view(np.uint8).ravel())
        self.scan_spare, self.scan_want = Scan(core.rp, core.n), Scan(core.rp, self.places)
        # the level the tank holds: linear waves over a moving surface do not quite carry the volume their heights
        # ask for (an error of the order of the waves' steepness), so the sides let in or out what is missing
        size = self.hi - self.lo
        self.area = float(size[0] * size[1])
        self.floor_open = not (0.0 < ocean.depth <= size[2] + 0.5 * dx)  # (else the floor is the sea bed)
        self.gates = float(2.0 * (size[0] + size[1]) * size[2] + (self.area if self.floor_open else 0.0))
        g = [np.linspace(self.lo[a], self.hi[a], 33)[:-1] + size[a] / 64 for a in range(2)]
        self.spots = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)
        self.level0 = float(ocean.height_at(self.spots, self.t0).mean())
        core.bufs["ocean_info"] = buffer(dev, 256)
        core.ocean = self
        core._drop_recordings()
        core._write_info()
        self.reset()

    def reset(self) -> None:
        """The start again (after the core's own reset): the spare particles are out of the water."""
        flag = np.zeros(self.core.n, np.uint32)
        flag[self.water :] = 2
        self.core.write("flag", flag)
        self.time, self.calls, self.missing, self.speed = self.t0, 0, 0, 0.0
        self.inside = self.water
        self._write_info(0.0)

    def _write_info(self, inflow: float) -> None:
        o, b = self.ocean, self.bufs
        sizes = [q.size for q in o.patches] + [1.0] * (3 - len(o.patches))
        raw = struct.pack("<9Q4i14fi", *[b[k].device_address for k in (
            "eta", "vel", "spare", "spare_sum", "want", "want_sum", "place", "cells", "count")],
            o.n, len(o.patches), LEVELS, self.places, *sizes, *self.lo, *self.hi[:2], float(self.hi[2]), self.deep,
            o.depth, self.width, self.rate, float(inflow), int(self.floor_open)).ljust(256, b"\0")  # (tiled: 0)
        self.core.bufs["ocean_info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def begin(self, dt: float) -> bool:
        """The ocean's height and velocity at the middle of the next ``dt`` seconds. True: there is water to step."""
        tables = self.ocean.tables(self.time + 0.5 * dt, self.deep)
        eta, vel = tables
        self.bufs["eta"].copy_from_numpy(eta.view(np.uint8).ravel())
        self.bufs["vel"].copy_from_numpy(vel.view(np.uint8).ravel())
        # metres the tank's level is short of the sea's by the end of this call, made good over CATCH_UP
        level = float(self.sampler(self.ocean, self.time + 0.5 * dt, self.deep, tables=tables)(self.spots, True).mean())
        have = (self.inside - self.water) * self.core.dx**3 / 8.0 / self.area
        inflow = (level - self.level0 - have) / max(CATCH_UP, 2.0 * dt) * self.area / self.gates
        self._write_info(inflow)
        self.speed = abs(inflow) + float(sum(np.sqrt((v[0] ** 2).sum(-1)).max() for v in vel))
        self.rewind()
        return True

    def rewind(self) -> None:
        self.bufs["count"].copy_from_numpy(np.array([self.calls * 4096, 0, 0, 0], np.uint32).view(np.uint8))

    def record(self, rec) -> None:
        c, b = self.core, self.bufs
        rec.dispatch(self.k["fo_tick"], 1, c._push())
        self._go(rec, "fo_spare", c.n)
        self._go(rec, "fo_want", self.places)
        self.scan_spare.record(rec, b["spare"], b["spare_sum"], c.n)
        self.scan_want.record(rec, b["want"], b["want_sum"], self.places)
        self._go(rec, "fo_place", self.places)
        self._go(rec, "fo_fill", c.n)

    _go = in_chunks

    def end(self, dt: float) -> None:
        got = self.bufs["count"].to_numpy().view(np.uint32)
        self.missing += int(got[1])
        self.inside = int(got[2])
        self.time += dt
        self.calls += 1

    def cell_mask(self) -> tuple[np.ndarray, np.ndarray]:
        """(first cell, mask of the cell columns that are simulated)."""
        a, b = (np.round(v[:2] / self.core.dx).astype(np.int64) for v in (self.lo, self.hi))
        return a, np.ones(tuple(b - a), bool)

    def sheet(self, extent: float, most: int = 560, top=None):
        """The sea's surface now, ``extent`` metres round the tank (flip/sheet.py). ``top(xy, z)``: the height of the
        tank's drawn surface near ``z`` (nan: none there)."""
        from .sheet import build

        sea = self.sampler(self.ocean, self.time, self.deep)
        first, mask = self.cell_mask()
        return build(lambda xy: self.hi[2] + sea(xy, True), self.core.dx, self.lo[:2] - extent, self.hi[:2] + extent,
                     first, mask, top, most)

    @staticmethod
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
