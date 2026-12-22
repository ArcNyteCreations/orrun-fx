# SPDX-License-Identifier: GPL-3.0-or-later
"""A path-traced cloud in numpy, to hold the viewport's cloud light against: delta tracking through a lumpy blob that
loses no light, the sun by ratio tracking, the sky where a path leaves. Slow and simple on purpose."""

import numpy as np

N = 48
VS = 1.0 / N  # the cloud's box is the unit cube
G = 0.6
EYE = (0.5, -0.75, 0.5)  # looks along +y, 60 degrees wide


def blob(tau: float) -> np.ndarray:
    """Extinction [1/m] of a lumpy ball, optical depth ``tau`` from its middle to its edge."""
    x = (np.arange(N) + 0.5) / N * 2 - 1
    X = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    r = np.linalg.norm(X * [1, 1, 1.2], axis=-1)
    r = r + 0.10 * np.sin(9 * X[..., 0] + 1) * np.sin(8 * X[..., 1]) * np.sin(9 * X[..., 2] + 2)
    return (np.clip((0.8 - r) / 0.12, 0, 1) * tau / 0.8).astype(np.float32)


def _density(a, p):
    q = p / VS - 0.5
    i = np.floor(q).astype(int)
    f = q - i
    s = 0.0
    for c in range(8):
        o = np.array([c & 1, (c >> 1) & 1, c >> 2])
        j = i + o
        ok = ((j >= 0) & (j < N)).all(1)
        j = np.clip(j, 0, N - 1)
        s = s + np.where(o == 1, f, 1 - f).prod(1) * ok * a[j[:, 0], j[:, 1], j[:, 2]]
    return s


def _to_sun(a, p, sun, rng):
    top = a.max()
    T = np.ones(len(p))
    act, q = np.arange(len(p)), p.copy()
    while len(act):
        q = q - (np.log(1 - rng.random(len(act))) / top)[:, None] * sun
        k = ((q > 0) & (q < 1)).all(1)
        act, q = act[k], q[k]
        T[act] *= 1 - _density(a, q) / top
        k = T[act] > 1e-3
        act, q = act[k], q[k]
    return T


def render(a, sun, key: float, sky: float, px: int = 16, spp: int = 24, seed: int = 0, dark: float = 0.0) -> np.ndarray:
    """(px, px) radiance over black: a sun of irradiance ``key`` from ``sun``, a sky of radiance ``sky`` overhead;
    ``dark`` of the light is lost at every scattering."""
    rng = np.random.default_rng(seed)
    top = a.max()
    sun = np.asarray(sun, float) / np.linalg.norm(sun)
    u = ((np.arange(px) + 0.5) / px * 2 - 1) * np.tan(np.radians(30))
    d = np.stack([np.repeat(u[None], px, 0), np.ones((px, px)), np.repeat(-u[:, None], px, 1)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1)[:, None]
    pix = np.tile(np.arange(px * px), spp)
    d = d[pix]
    o = np.repeat(np.array(EYE)[None], len(pix), 0)
    inv = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d)
    t0 = np.maximum(np.minimum(-o * inv, (1 - o) * inv).max(1), 0)
    ok = t0 < np.maximum(-o * inv, (1 - o) * inv).min(1)
    o, d, pix = (o + d * t0[:, None])[ok], d[ok], pix[ok]
    hit = np.zeros(len(pix), bool)
    img = np.zeros(px * px)
    while len(pix):
        o = o - d * (np.log(1 - rng.random(len(pix))) / top)[:, None]
        k = ((o > 0) & (o < 1)).all(1)
        out = ~k & hit
        np.add.at(img, pix[out], np.where(d[out, 2] > 0, sky, 0.0))
        o, d, pix, hit = o[k], d[k], pix[k], hit[k]
        i = np.flatnonzero(rng.random(len(pix)) < _density(a, o) / top)
        if not len(i):
            continue
        live = rng.random(len(i)) >= dark  # (a lost path ends here)
        gone, i = i[~live], i[live]
        if len(gone):
            keep = np.ones(len(pix), bool)
            keep[gone] = False
            o, d, pix, hit = o[keep], d[keep], pix[keep], hit[keep]
            i = (np.cumsum(keep) - 1)[i]
        w = d[i]
        if key > 0.0:
            ph = (1 - G * G) / (4 * np.pi * (1 + G * G - 2 * G * (w @ sun)) ** 1.5)
            np.add.at(img, pix[i], key * ph * _to_sun(a, o[i], sun, rng))
        s = (1 - G * G) / (1 - G + 2 * G * rng.random(len(i)))
        c = (1 + G * G - s * s) / (2 * G)
        b = np.sqrt(np.maximum(0, 1 - c * c))
        az = 2 * np.pi * rng.random(len(i))
        x = np.cross(w, np.where(np.abs(w[:, :1]) > 0.5, [[0, 1.0, 0]], [[1.0, 0, 0]]))
        x /= np.linalg.norm(x, axis=1)[:, None]
        y = np.cross(w, x)
        d[i] = c[:, None] * w + b[:, None] * (np.cos(az)[:, None] * x + np.sin(az)[:, None] * y)
        hit[i] = True
    return img.reshape(px, px) / spp
