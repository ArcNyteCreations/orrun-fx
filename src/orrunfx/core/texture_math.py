# SPDX-License-Identifier: GPL-3.0-or-later
# Follows the texture code of Cycles (kernel/svm: noise.h, fractal_noise.h, noisetex.h, voronoi.h, gabor.h, brick.h,
# white_noise.h; util/hash.h). SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al.; 2011-2026 Blender
# Foundation; 2013 Inigo Quilez. Licences of those files: BSD-3-Clause (noise.h), MIT (parts of voronoi.h), Apache-2.0.
"""Textures that look the same as Blender's, for value wires (docs/VALUES.md): noise and its fractals, Voronoi, Gabor, brick
and white noise. This is the NumPy side; ``simkit/shaders/texlib.slang`` has the same functions for the graphics card.

Every function takes positions as (n, 4) arrays of 32-bit floats of which the first ``dim`` numbers count (Blender's
"1D" textures use W: callers put it first), and arrays of n numbers for the settings.
"""

from __future__ import annotations

import math

import numpy as np

F, U, I = np.float32, np.uint32, np.int32
NOISES = ("fbm", "multifractal", "hybrid_multifractal", "ridged_multifractal", "hetero_terrain")
FEATURES = ("f1", "f2", "smooth_f1", "distance_to_edge", "n_sphere_radius")
METRICS = ("euclidean", "manhattan", "chebychev", "minkowski")
_SCALE = {1: F(0.25), 2: F(0.6616), 3: F(0.9820), 4: F(0.8344)}  # brings gradient noise to -1..1
_BIG = F(3.4028235e38)


# -- hashes ----------------------------------------------------------------------------------------------------
def _rot(x, k):
    return (x << U(k)) | (x >> U(32 - k))


def _final(a, b, c):
    c = (c ^ b) - _rot(b, 14)
    a = (a ^ c) - _rot(c, 11)
    b = (b ^ a) - _rot(a, 25)
    c = (c ^ b) - _rot(b, 16)
    a = (a ^ c) - _rot(c, 4)
    b = (b ^ a) - _rot(a, 14)
    return (c ^ b) - _rot(b, 24)


def jenkins(*k):
    """Bob Jenkins' lookup3 of 1 to 4 arrays of 32-bit whole numbers."""
    s = U((0xDEADBEEF + (len(k) << 2) + 13) & 0xFFFFFFFF)
    a = s + k[0]
    b = s + (k[1] if len(k) > 1 else U(0))
    c = s + (k[2] if len(k) > 2 else U(0))
    if len(k) == 4:
        a = (a - c) ^ _rot(c, 4)
        c = c + b
        b = (b - a) ^ _rot(a, 6)
        a = a + c
        c = (c - b) ^ _rot(b, 8)
        b = b + a
        a = (a - c) ^ _rot(c, 16)
        c = c + b
        b = (b - a) ^ _rot(a, 19)
        a = a + c
        c = (c - b) ^ _rot(b, 4)
        b = b + a
        a = a + k[3]
    return _final(np.atleast_1d(a), np.atleast_1d(b), np.atleast_1d(c))


def _unit(h):
    return h.astype(F) * F(1.0 / 0xFFFFFFFF)


def hashf(*x):
    """0..1 from 1 to 4 numbers, by their bits."""
    n = max(np.size(v) for v in x)
    return _unit(jenkins(*(np.broadcast_to(np.asarray(v, F), (n,)).copy().view(U) for v in x)))


def white_noise(p, dim: int, colour: bool = False):
    x = [p[:, k] for k in range(dim)]
    if not colour:
        return hashf(*x)
    if dim == 4:
        rest = (hashf(x[2], x[0], x[3], x[1]), hashf(x[3], x[2], x[1], x[0]))
    else:
        rest = (hashf(*x, 1.0), hashf(*x, 2.0))
    return np.stack([hashf(*x), *rest], 1)


def _pcg(v: np.ndarray) -> np.ndarray:
    """PCG 2D, 3D or 4D of whole numbers (n, d), as 0..1."""
    d = v.shape[1]
    x = [c * I(1664525) + I(1013904223) for c in v.astype(I).T]

    def stir():
        if d == 2:
            x[0] = x[0] + x[1] * I(1664525)
            x[1] = x[1] + x[0] * I(1664525)
        elif d == 3:
            x[0] = x[0] + x[1] * x[2]
            x[1] = x[1] + x[2] * x[0]
            x[2] = x[2] + x[0] * x[1]
        else:
            x[0] = x[0] + x[1] * x[3]
            x[1] = x[1] + x[2] * x[0]
            x[2] = x[2] + x[0] * x[1]
            x[3] = x[3] + x[1] * x[2]

    stir()
    x[:] = [c ^ (c >> I(16)) for c in x]
    stir()
    return np.stack([(c & I(0x7FFFFFFF)).astype(F) for c in x], 1) * F(1.0 / 0x7FFFFFFF)


# -- gradient noise and its fractals ------------------------------------------------------------------------------
def _neg(v, on):
    return np.where(on != 0, -v, v)


def _grad(h, x):
    if len(x) == 1:
        h = h & U(15)
        return _neg((U(1) + (h & U(7))).astype(F), h & U(8)) * x[0]
    if len(x) == 2:
        h = h & U(7)
        return _neg(np.where(h < 4, x[0], x[1]), h & U(1)) + _neg(F(2) * np.where(h < 4, x[1], x[0]), h & U(2))
    if len(x) == 3:
        h = h & U(15)
        vt = np.where((h == 12) | (h == 14), x[0], x[2])
        return _neg(np.where(h < 8, x[0], x[1]), h & U(1)) + _neg(np.where(h < 4, x[1], vt), h & U(2))
    h = h & U(31)
    return _neg(np.where(h < 24, x[0], x[1]), h & U(1)) + _neg(np.where(h < 16, x[1], x[2]), h & U(2)) + \
        _neg(np.where(h < 8, x[2], x[3]), h & U(4))


def snoise(p, dim: int):
    """Gradient noise, about -1..1."""
    p = p[:, :dim]
    p = np.fmod(p, F(100000)) + F(0.5) * (np.abs(p) >= F(1000000))
    fl = np.floor(p)
    f = p - fl
    c = fl.astype(I).view(U)
    q = f * f * f * (f * (f * F(6) - F(15)) + F(10))
    v = [_grad(jenkins(*(c[:, d] + U(k >> d & 1) for d in range(dim))), [f[:, d] - F(k >> d & 1) for d in range(dim)])
         for k in range(1 << dim)]
    for d in range(dim):
        t = q[:, d]
        v = [a * (F(1) - t) + b * t for a, b in zip(v[::2], v[1::2], strict=True)]
    return v[0] * _SCALE[dim]


def _some(p, dim, on):
    """:func:`snoise` where ``on``, 0 elsewhere."""
    if on.all():
        return snoise(p, dim)
    out = np.zeros(len(p), F)
    if on.any():
        out[on] = snoise(p[on], dim)
    return out


def fractal(p, dim: int, kind: str, detail, rough, lac, offset, gain, normalize: bool):
    whole = np.floor(detail)
    rest = detail - whole
    last = int(whole.max(initial=0))
    row = lambda x: x[:, None]  # noqa: E731
    one, zero = np.ones(len(p), F), np.zeros(len(p), F)
    if kind == "fbm":
        scale, amp, top, total = one, one, zero, zero
        for i in range(last + 1):
            on = whole >= i
            total = total + _some(row(scale) * p, dim, on) * amp * on
            top = np.where(on, top + amp, top)
            amp, scale = np.where(on, amp * rough, amp), np.where(on, scale * lac, scale)
        half = F(0.5)
        full = half * total / top + half if normalize else total
        part = rest != 0
        if not part.any():
            return full
        more = total + _some(row(scale) * p, dim, part) * amp
        if normalize:
            more = half * more / (top + amp) + half
        return np.where(part, full * (F(1) - rest) + more * rest, full)
    if kind == "multifractal":
        value, pwr = one, one
        for i in range(last + 1):
            on = whole >= i
            value = np.where(on, value * (pwr * _some(p, dim, on) + F(1)), value)
            pwr = np.where(on, pwr * rough, pwr)
            p = np.where(row(on), p * row(lac), p)
        return value * (rest * pwr * _some(p, dim, rest != 0) + F(1))
    if kind == "hetero_terrain":
        pwr, value = rough, offset + snoise(p, dim)
        p = p * row(lac)
        for i in range(1, last + 1):
            on = whole >= i
            value = value + (_some(p, dim, on) + offset) * pwr * value * on
            pwr = np.where(on, pwr * rough, pwr)
            p = np.where(row(on), p * row(lac), p)
        return value + rest * (_some(p, dim, rest != 0) + offset) * pwr * value
    if kind == "hybrid_multifractal":
        pwr, value, weight = one, zero, one
        for i in range(last + 1):
            on = (weight > F(0.001)) & (whole >= i)
            w = np.minimum(weight, F(1))
            sig = (_some(p, dim, on) + offset) * pwr
            value = np.where(on, value + w * sig, value)
            weight = np.where(on, w * gain * sig, weight)
            pwr = np.where(on, pwr * rough, pwr)
            p = np.where(row(on), p * row(lac), p)
        on = (rest != 0) & (weight > F(0.001))
        return np.where(on, value + rest * np.minimum(weight, F(1)) * (_some(p, dim, on) + offset) * pwr, value)
    sig = offset - np.abs(snoise(p, dim))  # ridged
    sig = sig * sig
    value, pwr = sig, rough
    for i in range(1, last + 1):
        on = whole >= i
        p = p * row(lac)
        s = offset - np.abs(_some(p, dim, on))
        sig = np.where(on, s * s * np.clip(sig * gain, F(0), F(1)), sig)
        value = np.where(on, value + sig * pwr, value)
        pwr = pwr * rough
    return value


def _offset(seed: int, dim: int):
    if dim == 1:
        return F(100) + hashf(F(seed)) * F(100)
    return np.concatenate([F(100) + hashf(F(seed), F(k)) * F(100) for k in range(dim)])


def _shift(p, seed: int, dim: int):
    out = p.copy()
    out[:, :dim] += _offset(seed, dim)
    return out


def noise(p, dim: int, kind: str, normalize: bool, colour: bool, detail, rough, lac, offset, gain, distortion):
    """Blender's Noise Texture: its value, or its colour (whose red is the value)."""
    detail, rough = np.clip(detail, F(0), F(15)), np.maximum(rough, F(0))
    if (distortion != 0).any():
        p = p.copy()
        p[:, :dim] += np.stack([snoise(_shift(p, k, dim), dim) for k in range(dim)], 1) * distortion[:, None]

    def one(q):
        return fractal(q, dim, kind, detail, rough, lac, offset, gain, normalize)

    if not colour:
        return one(p)
    return np.stack([one(p), one(_shift(p, dim, dim)), one(_shift(p, dim + 1, dim))], 1)


# -- Voronoi ---------------------------------------------------------------------------------------------------
def _cell_point(c, dim: int):
    """Where in its cell a cell's point is, 0..1 (n, dim)."""
    return hashf(c[:, 0].astype(F))[:, None] if dim == 1 else _pcg(c)


def _cell_colour(c, dim: int):
    if dim == 1:
        x = c[:, 0].astype(F)
        return np.stack([hashf(x), hashf(x, 1.0), hashf(x, 2.0)], 1)
    return _pcg(np.column_stack([c, np.zeros(len(c), I)]) if dim == 2 else c)[:, :3]


def _far(a, metric: str, exponent):
    a = np.abs(a)
    if metric == "euclidean" or a.shape[1] == 1:
        return np.sqrt((a * a).sum(1, dtype=F))
    if metric == "manhattan":
        return a.sum(1, dtype=F)
    if metric == "chebychev":
        return a.max(1)
    return np.power(np.power(a, exponent[:, None]).sum(1, dtype=F), F(1) / exponent)


def _around(dim: int, r: int):
    """The cells round one, the first direction fastest."""
    g = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * dim, indexing="ij"), -1).reshape(-1, dim)
    return g[:, ::-1].astype(I)


def _mix(a, b, t):
    return a * (F(1) - t) + b * t


def _cells(x, dim: int, feature: str, metric: str, smooth, exponent, random):
    """One octave: distance, colour, position."""
    fl = np.floor(x)
    at, cell = x - fl, fl.astype(I)
    n, r1 = len(x), random[:, None]
    if feature == "smooth_f1":
        dist, col, pos = np.zeros(n, F), np.zeros((n, 3), F), np.zeros((n, dim), F)
        for k, o in enumerate(_around(dim, 2)):
            pt = o.astype(F) + _cell_point(cell + o, dim) * r1
            d = _far(pt - at, metric, exponent)
            t = np.clip(F(0.5) + F(0.5) * (dist - d) / smooth, F(0), F(1))
            h = np.ones(n, F) if k == 0 else (F(3) - F(2) * t) * (t * t)
            fix = smooth * h * (F(1) - h)
            dist = _mix(dist, d, h) - fix
            fix = (fix / (F(1) + F(3) * smooth))[:, None]
            h = h[:, None]
            col = _mix(col, _cell_colour(cell + o, dim), h) - fix
            pos = _mix(pos, pt, h) - fix
        return dist, col, pos + fl
    d1, d2 = np.full(n, _BIG), np.full(n, _BIG)
    o1, o2 = np.zeros((n, dim), I), np.zeros((n, dim), I)
    p1, p2 = np.zeros((n, dim), F), np.zeros((n, dim), F)
    for o in _around(dim, 1):
        pt = o.astype(F) + _cell_point(cell + o, dim) * r1
        d = _far(pt - at, metric, exponent)
        near = d < d1
        mid = ~near & (d < d2)
        a, b = near[:, None], mid[:, None]
        d2 = np.where(near, d1, np.where(mid, d, d2))
        o2 = np.where(a, o1, np.where(b, o, o2))
        p2 = np.where(a, p1, np.where(b, pt, p2))
        d1, o1, p1 = np.where(near, d, d1), np.where(a, o, o1), np.where(a, pt, p1)
    if feature == "f2":
        d1, o1, p1 = d2, o2, p2
    return d1, _cell_colour(cell + o1, dim), p1 + fl


def _edge(x, dim: int, random):
    fl = np.floor(x)
    at, cell, r1 = x - fl, fl.astype(I), random[:, None]
    if dim == 1:
        mid, left, right = (F(k) + _cell_point(cell + I(k), 1)[:, 0] * random for k in (0, -1, 1))
        return np.minimum(np.abs((mid + left) / F(2) - at[:, 0]), np.abs((mid + right) / F(2) - at[:, 0]))
    to = [o.astype(F) + _cell_point(cell + o, dim) * r1 - at for o in _around(dim, 1)]
    best, close = np.full(len(x), _BIG), np.zeros((len(x), dim), F)
    for v in to:
        d = (v * v).sum(1, dtype=F)
        on = d < best
        best, close = np.where(on, d, best), np.where(on[:, None], v, close)
    best = np.full(len(x), _BIG)
    for v in to:
        e = v - close
        q = (e * e).sum(1, dtype=F)
        d = ((close + v) / F(2) * (e / np.sqrt(np.where(q > 0, q, F(1)))[:, None])).sum(1, dtype=F)
        best = np.where(q > F(0.0001), np.minimum(best, d), best)
    return best


def _radius(x, dim: int, random):
    fl = np.floor(x)
    at, cell, r1 = x - fl, fl.astype(I), random[:, None]
    n = len(x)
    best, close, co = np.full(n, _BIG), np.zeros((n, dim), F), np.zeros((n, dim), I)
    for o in _around(dim, 1):
        pt = o.astype(F) + _cell_point(cell + o, dim) * r1
        d = ((pt - at) ** 2).sum(1, dtype=F)
        on = d < best
        best, close, co = np.where(on, d, best), np.where(on[:, None], pt, close), np.where(on[:, None], o, co)
    best = np.full(n, _BIG)
    for o in _around(dim, 1):
        if o.any():
            pt = (o + co).astype(F) + _cell_point(cell + co + o, dim) * r1
            best = np.minimum(best, ((close - pt) ** 2).sum(1, dtype=F))
    return np.sqrt(best) / F(2)


def voronoi(p, dim: int, feature: str, metric: str, normalize: bool, part: str, scale, detail, rough, lac, smooth, exponent, random):
    """Blender's Voronoi Texture at ``p`` (already times ``scale``). ``part``: "distance" (or the radius), "colour" or
    "position" (n, 4)."""
    p = p[:, :dim]
    detail, rough, random = np.clip(detail, F(0), F(15)), np.clip(rough, F(0), F(1)), np.clip(random, F(0), F(1))
    smooth = np.clip(smooth / F(2), F(0), F(0.5))
    n = len(p)
    if feature == "n_sphere_radius":
        return _radius(p, dim, random)
    edge = feature == "distance_to_edge"
    half = F(0.5) + F(0.5) * random
    if edge:
        reach = half
    else:
        reach = half if dim == 1 else _far(np.repeat(half[:, None], dim, 1), metric, exponent)
        reach = reach * F(2 if feature == "f2" else 1)
    amp, size = np.ones(n, F), np.ones(n, F)
    top = reach if edge else np.zeros(n, F)
    dist = np.full(n, F(8) if edge else F(0))
    col, pos = np.zeros((n, 3), F), np.zeros((n, dim), F)
    single = (detail == 0) | (rough == 0)
    rest = detail - np.floor(detail)
    row = lambda x: x[:, None]  # noqa: E731
    for i in range(int(np.ceil(np.where(single, F(0), detail)).max(initial=0)) + 1):
        x = p * row(size)
        whole, part_on = ~single & (i <= detail), ~single & (i > detail) & (i <= np.ceil(detail)) & (rest != 0)
        first = single & (i == 0)
        if edge:
            d = _edge(x, dim, random)
            near = _mix(dist, np.minimum(dist, d / size), amp)
            most = _mix(top, reach / size, amp)
            dist = np.where(first, d, np.where(whole, near, np.where(part_on, _mix(dist, np.minimum(dist, near), rest), dist)))
            top = np.where(whole, most, np.where(part_on, _mix(top, most, rest), top))
        else:
            if feature == "smooth_f1" and (smooth == 0).any():
                a, b = _cells(x, dim, "f1", metric, smooth, exponent, random), \
                    _cells(x, dim, feature, metric, np.where(smooth == 0, F(1), smooth), exponent, random)
                o = smooth == 0
                d, c, q = np.where(o, a[0], b[0]), np.where(row(o), a[1], b[1]), np.where(row(o), a[2], b[2])
            else:
                d, c, q = _cells(x, dim, feature, metric, smooth, exponent, random)
            k = np.where(whole | first, F(1), np.where(part_on, rest, F(0)))
            to = _mix(pos, q / row(size), row(amp))
            dist = np.where(first, d, dist + d * amp * k)
            col = np.where(row(first), c, col + c * row(amp * k))
            pos = np.where(row(first), q, _mix(pos, to, row(k)))
            top = np.where(first, F(1), top + amp * k)
        size, amp = np.where(whole, size * lac, size), np.where(whole, amp * rough, amp)
    if part == "distance":
        return dist / (top if edge else top * reach) if normalize else dist
    if part == "colour":
        return col / row(top) if normalize else col
    pos = np.where(row(scale != 0), pos / row(np.where(scale != 0, scale, F(1))), F(0))
    out = np.zeros((n, 4), F)
    if dim == 1:
        out[:, 3] = pos[:, 0]
    else:
        out[:, :dim] = pos
    return out


# -- Gabor -------------------------------------------------------------------------------------------------------
_PI = F(math.pi)


def gabor(p, dim: int, frequency, anisotropy, turn, axis):
    """Blender's Gabor Texture at ``p`` (already times the scale): value, phase and intensity (n, 3)."""
    freq, iso = np.maximum(frequency, F(0.001)), F(1) - np.clip(anisotropy, F(0), F(1))
    fl = np.floor(p[:, :dim])
    at = p[:, :dim] - fl
    re, im = np.zeros(len(p), F), np.zeros(len(p), F)
    if dim == 3:
        ln = np.sqrt((axis * axis).sum(1, dtype=F))
        axis = axis / np.where(ln == 0, F(1), ln)[:, None]
        flat = np.sqrt(axis[:, 0] ** 2 + axis[:, 1] ** 2)
        inc = np.arccos(np.clip(axis[:, 2], F(-1), F(1)))
        azi = np.where(axis[:, 1] < 0, F(-1), F(1)) * np.arccos(np.clip(axis[:, 0] / np.where(flat == 0, F(1), flat), F(-1), F(1)))
    for o in _around(dim, 1).astype(F):
        c, q = fl + o, at - o
        cs = [c[:, k] for k in range(dim)]
        for i in range(8):
            if dim == 2:
                centre = np.stack([hashf(*cs, F(i * 3 + 1)), hashf(F(i * 3 + 1), *cs)], 1)
            else:
                s = F(i * 3 + 1)
                centre = np.stack([hashf(*cs, s), hashf(cs[2], cs[0], s, cs[1]), hashf(s, cs[2], cs[1], cs[0])], 1)
            d = q - centre
            r2 = (d * d).sum(1, dtype=F)
            on = r2 < 1
            if not on.any():
                continue
            s = F(i * 3)
            if dim == 2:
                a = turn + (hashf(*cs, s) - F(0.5)) * _PI * iso
                along = d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a)
            else:
                a, b = inc + hashf(*cs, s) * _PI * iso, azi + hashf(cs[2], cs[0], s, cs[1]) * _PI * iso
                w = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], 1)
                along = (d * np.where((iso == 0)[:, None], axis, w)).sum(1, dtype=F)
            sign = np.where(hashf(*cs, F(i * 3 + 2)) < F(0.5), F(-1), F(1))
            e = np.exp(-_PI * r2) * (F(0.5) + F(0.5) * np.cos(_PI * r2)) * sign * on
            t = F(2) * _PI * along * freq
            re += e * np.cos(t)
            im += e * np.sin(t)
    norm = F(6.0 * math.sqrt(8 * 0.5 * (0.25 if dim == 2 else 1 / (4 * math.sqrt(2)))))
    return np.stack([im / norm * F(0.5) + F(0.5), (np.arctan2(im, re) + _PI) / (F(2) * _PI), np.sqrt(re * re + im * im) / norm], 1)


# -- brick -------------------------------------------------------------------------------------------------------
def _brick_random(n):
    n = (n + U(1013)) & U(0x7FFFFFFF)
    n = (n >> U(13)) ^ n
    return F(0.5) * (((n * (n * n * U(60493) + U(19990303)) + U(1376312589)) & U(0x7FFFFFFF)).astype(F) / F(1073741824))


def brick(p, offset_every: int, squash_every: int, mortar, mortar_smooth, bias, width, height, offset, squash):
    """Blender's Brick Texture at ``p`` (already times the scale): how far a brick is towards the second colour, and how
    much is mortar (n, 2)."""
    row = np.floor(p[:, 1] / height).astype(I)
    shift = np.zeros(len(p), F)
    if offset_every and squash_every:  # (C's remainder keeps the sign; only whether it is 0 matters)
        width = np.where(row % squash_every != 0, width, width * squash)
        shift = np.where(row % offset_every != 0, F(0), width * offset)
    num = np.floor((p[:, 0] + shift) / width).astype(I)
    x, y = p[:, 0] + shift - width * num.astype(F), p[:, 1] - height * row.astype(F)
    tint = np.clip(_brick_random((row << I(16)).view(U) + (num & I(0xFFFF)).view(U)) + bias, F(0), F(1))
    near = np.minimum(np.minimum(x, y), np.minimum(width - x, height - y))
    t = np.clip((F(1) - near / np.where(mortar == 0, F(1), mortar)) / np.where(mortar_smooth == 0, F(1), mortar_smooth), F(0), F(1))
    m = np.where(near >= mortar, F(0), np.where(mortar_smooth == 0, F(1), t * t * (F(3) - F(2) * t)))
    return np.stack([tint, m], 1)
