# SPDX-License-Identifier: GPL-3.0-or-later
"""Cleaning up keys (docs/plans/motion-cleanup.md M3): flips, shake, too many keys. Pure functions of numbers; the commands are in
rig/clean_commands.py.

Angles are degrees. ``Y`` is (frames, channels). Fewer keys: cubic pieces that join smoothly, fitted to all frames at once by least
squares, a key added where the fit is worst until every frame is as near as asked, and taken out again where it is not missed."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .modifiers import gauss

EXACT = 1e8  # a value that has to be met counts this much more than one that is only fitted


class CleanError(ValueError):
    """What cannot be cleaned; the message says why."""


# -- flips -----------------------------------------------------------------------------------------------------------------
def unwrap(y, period: float = 360.0) -> np.ndarray:
    """An angle without its whole turns from one key to the next: each is the one nearest to the key before it."""
    y = np.asarray(y, float)
    return y - period * np.r_[0.0, np.cumsum(np.round(np.diff(y) / period))] if len(y) else y.copy()


def mirrored(E, out) -> np.ndarray:
    """(N,) which rows :func:`unflip` wrote the second way: there Y runs backwards."""
    return np.round((np.asarray(out, float)[:, 0] - np.asarray(E, float)[:, 0]) / 180.0).astype(int) % 2 == 1


def carried_on(E, before, after) -> np.ndarray:
    """Rows ``E`` that come after a repaired stretch, written as its last row was: from ``before`` to ``after``. They go on from it as
    they did, and every turn stays what it is."""
    E, before, after = np.array(E, float), np.asarray(before, float), np.asarray(after, float)
    if mirrored(before[None], after[None])[0]:
        flip = lambda e: np.stack([e[..., 0] + 180.0, 180.0 - e[..., 1], e[..., 2] + 180.0], -1)  # noqa: E731
        return flip(E) + (after - flip(before))
    return E + (after - before)


def unflip(E) -> np.ndarray:
    """(N, 3) turns about X, Y and Z (R = Rz Ry Rx) as those nearest to the key before: whole turns off, and the second way to
    say the same turn (x + 180, 180 - y, z + 180) where it is nearer. Every key's turn stays what it is."""
    out = np.array(E, float)
    for i in range(1, len(out)):
        was = out[i - 1]
        x, y, z = out[i]
        ways = np.array([[x, y, z], [x + 180.0, 180.0 - y, z + 180.0]])
        ways -= 360.0 * np.round((ways - was) / 360.0)
        far = np.abs(ways - was).sum(1)
        if far[1] < far[0] - 1e-9:
            out[i] = ways[1]
        elif np.abs(ways[0] - out[i]).max() > 1e-9:
            out[i] = ways[0]
    return out


# -- shake -----------------------------------------------------------------------------------------------------------------
def gaussian(at: Callable[[np.ndarray], np.ndarray], frames, span: tuple[float, float], sigma: float = 2.0, width: int = 6,
             factor: float = 1.0) -> np.ndarray:  # fmt: skip
    """The curve ``at`` (times -> values) evened out at ``frames``: the mean of the ``width`` frames on either side, the near ones
    counting more. Past the ends of ``span`` it goes on as its end is."""
    f = np.asarray(frames, float)
    n = int(width)
    k = np.arange(-n, n + 1)
    y = np.asarray(at(np.clip(f[:, None] + k[None], *span).ravel()), float).reshape(len(f), 2 * n + 1, -1)
    here = np.asarray(at(f), float).reshape(len(f), -1)
    return here + factor * (np.einsum("k,fkc->fc", gauss(sigma, n), y) - here)


def butterworth(at: Callable[[np.ndarray], np.ndarray], frames, span: tuple[float, float], fps: float, cutoff: float = 3.0, order: int = 4,
                samples: int = 1, blend: float = 1.0, ends: float = 0.0) -> np.ndarray:  # fmt: skip
    """The curve ``at`` without what shakes faster than ``cutoff`` times a second, run forwards and backwards so nothing comes late.
    ``samples`` a frame; ``ends``: frames over which it comes in at both ends."""
    from scipy.signal import butter, sosfiltfilt

    f, rate = np.asarray(frames, float), float(fps) * samples
    if not 0.0 < cutoff < 0.5 * rate:
        raise CleanError(f"cutoff: above 0 and below {0.5 * rate:g} (half the samples a second)")
    t = np.arange(int(round((span[1] - span[0]) * samples)) + 1) / samples + span[0]
    y = np.asarray(at(t), float).reshape(len(t), -1)
    sos = butter(int(order), cutoff, fs=rate, output="sos")
    least = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    if len(t) < 4:
        raise CleanError("a filter needs at least 4 frames")
    smooth = sosfiltfilt(sos, y, axis=0, padlen=min(int(least), len(t) - 1))
    here = np.asarray(at(f), float).reshape(len(f), -1)
    got = np.stack([np.interp(f, t, c) for c in smooth.T], 1)
    w = np.full(len(f), float(blend))
    if ends > 0.0:
        w *= np.clip(np.minimum(f - span[0], span[1] - f) / ends, 0.0, 1.0)
    return here + w[:, None] * (got - here)


def _middle(b: float) -> float:
    """The median of what squared singular values of pure noise come to, for a table ``b`` times as wide as long (Marchenko and
    Pastur 1967)."""
    lo, hi = (1.0 - math.sqrt(b)) ** 2, (1.0 + math.sqrt(b)) ** 2
    x = np.linspace(lo, hi, 2002)[1:-1]
    p = np.cumsum(np.sqrt((hi - x) * (x - lo)) / x)
    return float(x[np.searchsorted(p, 0.5 * p[-1])])


def together(Y, strength: float = 1.5, window: int = 144, near: int = 9) -> np.ndarray:
    """Many channels without the shake each has by itself: a body moves as one, its shake does not. How strong the shake is comes
    from the channels themselves, so a calm recording stays as it is. The channels are turned into the few ways they move
    together, and in each the rates at which it moves no more than shake would are taken down (a Wiener filter).
    ``Y`` (N, C) in one unit; windows that overlap by half."""
    from scipy.fft import dct, idct
    from scipy.ndimage import uniform_filter1d

    Y = np.asarray(Y, float)
    N = len(Y)
    on = np.ptp(Y, axis=0) > 1e-9 if N else np.zeros(Y.shape[1], bool)
    if N < 12 or on.sum() < 6:
        return Y.copy()
    size = min(N, window)
    starts = sorted({*range(0, N - size, max(size // 2, 1)), N - size})
    out, total = np.zeros((N, int(on.sum()))), np.zeros(N)
    for a in starts:
        X = Y[a : a + size, on]
        mean = X.mean(0)
        U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
        n, c = max(X.shape), min(X.shape)
        shake = float(np.median(s)) ** 2 / (_middle(c / n) * n)
        Z = dct(U * s, axis=0, norm="ortho")
        power = uniform_filter1d(Z**2, near, axis=0, mode="nearest")
        Z *= np.clip(1.0 - strength * shake / np.maximum(power, 1e-300), 0.0, 1.0)
        w = np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2 + 1e-3
        out[a : a + size] += w[:, None] * (mean + idct(Z, axis=0, norm="ortho") @ Vt)
        total[a : a + size] += w
    got = Y.copy()
    got[:, on] = out / total[:, None]
    return got


# -- fewer keys --------------------------------------------------------------------------------------------------------------
@dataclass
class Fit:
    """Keys at rows ``at`` of the frames, with a value and a speed (per frame) for each channel."""

    at: np.ndarray  # (K,)
    v: np.ndarray  # (K, C)
    d: np.ndarray  # (K, C)


def _basis(u, h):
    u2 = u * u
    u3 = u2 * u
    return np.stack([2 * u3 - 3 * u2 + 1, h * (u3 - 2 * u2 + u), 3 * u2 - 2 * u3, h * (u3 - u2)])


def curve_of(t, fit: Fit) -> np.ndarray:
    """(N, C) what the fitted keys play at the frames ``t``."""
    t = np.asarray(t, float)
    tk = t[fit.at]
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, len(tk) - 2)
    h = tk[i + 1] - tk[i]
    B = _basis((t - tk[i]) / h, h)[..., None]
    return B[0] * fit.v[i] + B[1] * fit.d[i] + B[2] * fit.v[i + 1] + B[3] * fit.d[i + 1]


def _solve(t, Y, at, exact) -> Fit:
    """The best values and speeds of keys at rows ``at``; those of ``exact`` keep their own value."""
    from scipy.linalg import solveh_banded

    t, at, K = np.asarray(t, float), np.asarray(at), len(at)
    tk = t[at]
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, K - 2)
    h = tk[i + 1] - tk[i]
    B = _basis((t - tk[i]) / h, h)  # (4, N): value, speed here; value, speed at the next
    A, rhs = np.zeros((4, 2 * K)), np.zeros((2 * K, Y.shape[1]))
    for a in range(4):
        np.add.at(rhs, 2 * i + a, B[a][:, None] * Y)
        for b in range(a, 4):
            np.add.at(A[3 - (b - a)], 2 * i + b, B[a] * B[b])
    pin = np.asarray(exact, float) * EXACT
    A[3, 2 * np.arange(K)] += pin + 1e-9
    rhs[2 * np.arange(K)] += (pin + 1e-9)[:, None] * Y[at]
    # a speed that nothing between two keys says anything about: straight on to its neighbours
    ref = np.gradient(Y, t, axis=0)[at] if len(t) > 1 else np.zeros((K, Y.shape[1]))
    w = 1e-6 * np.gradient(tk) ** 2
    A[3, 2 * np.arange(K) + 1] += w
    rhs[2 * np.arange(K) + 1] += w[:, None] * ref
    x = solveh_banded(A, rhs, check_finite=False)
    return Fit(at, x[0::2], x[1::2])


def _errors(t, Y, fit: Fit, allowed, judge) -> np.ndarray:
    """(N,) how far off each frame is; 1 is as far as allowed."""
    now = curve_of(t, fit)
    e = (np.abs(now - Y) / allowed).max(1)
    return e if judge is None else np.maximum(e, judge(now, slice(0, len(e))))


def fewer(t, Y, allowed, judge: Callable[[np.ndarray, slice], np.ndarray] | None = None, keep=(), can=None) -> Fit:
    """The fewest keys found that keep every frame of ``Y`` within ``allowed`` (one number, or one a channel). ``judge``: (values,
    which rows they are) -> another measure of how far off each is, 1 being the most. ``keep``: rows that stay keys.
    ``can``: (N,) which rows may be keys (left out: all); with few of them the curve may stay further off than ``allowed``."""
    t, Y = np.asarray(t, float), np.asarray(Y, float)
    N = len(t)
    allowed = np.maximum(np.broadcast_to(np.asarray(allowed, float), (Y.shape[1],)), 1e-9)
    if N < 3:
        at = np.arange(N)
        if N < 2:
            return Fit(at, Y.copy(), np.zeros_like(Y))
        return Fit(at, Y.copy(), np.repeat((Y[1:] - Y[:1]) / (t[1] - t[0]), 2, 0))
    stay = np.zeros(N, bool)
    stay[[0, N - 1, *(int(k) for k in keep)]] = True
    key: Any = stay.copy()
    exact: Any = np.zeros(N, bool)
    exact[[0, N - 1]] = True
    fit = _solve(t, Y, np.flatnonzero(key), exact[key])
    e = _errors(t, Y, fit, allowed, judge)
    more = True
    while e.max() > 1.0 and more:
        at, more = np.flatnonzero(key), False
        for a, b in zip(at[:-1], at[1:], strict=True):
            j = int(a) + int(np.argmax(e[a : b + 1]))
            if e[j] <= 1.0:
                continue
            free = np.arange(int(a) + 1, int(b)) if can is None else int(a) + 1 + np.flatnonzero(can[a + 1 : b])
            if key[j] or not len(free):  # a key itself is off: it stops giving way to its neighbours
                if not exact[a] or not exact[b]:
                    exact[a] = exact[b] = more = True
                    continue
                if not len(free):
                    continue
                j = (a + b) // 2
            # split where it is worst, but not right beside a key when there is room
            j = min(max(j, a + max(1, (b - a) // 6)), b - max(1, (b - a) // 6))
            key[free[np.argmin(np.abs(free - j))]] = more = True
        fit = _solve(t, Y, np.flatnonzero(key), exact[key])
        e = _errors(t, Y, fit, allowed, judge)
    return _thinned(t, Y, fit, exact, stay, allowed, judge)


AROUND = 3  # keys on either side that are fitted again when one goes


def _thinned(t, Y, fit: Fit, exact, stay, allowed, judge) -> Fit:
    """Keys taken out again one by one, the least needed first, as long as every frame stays near enough."""
    at, v, d = list(fit.at), list(fit.v), list(fit.d)

    def without(n: int):
        """(cost, first, after, fit) of the keys around key ``n`` when it is gone; its outer keys stay exactly as they are."""
        a, b = max(0, n - AROUND), min(len(at) - 1, n + AROUND)
        rows = slice(at[a], at[b] + 1)
        ks = [i for i in range(a, b + 1) if i != n]
        Yl, tl = Y[rows], t[rows]
        local = np.array([at[i] - at[a] for i in ks])
        # the outer keys' values and speeds are known: only the rest is fitted
        got = _pinned(tl, Yl, local, np.array([exact[at[i]] for i in ks]), v[a], d[a], v[b], d[b])
        now = curve_of(tl, got)
        e = (np.abs(now - Yl) / allowed).max(1)
        if judge is not None and e.max() <= 1.0:
            e = np.maximum(e, judge(now, rows))
        return float(e.max()), a, b, got

    cost = [math.inf if stay[k] else without(i)[0] for i, k in enumerate(at)]
    while len(at) > 2:
        n = int(np.argmin(cost))
        if cost[n] > 1.0:
            break
        c, a, b, got = without(n)
        if c > 1.0:
            cost[n] = c
            continue
        at[a : b + 1] = [int(at[a] + k) for k in got.at]
        v[a : b + 1], d[a : b + 1] = list(got.v), list(got.d)
        del cost[n]
        for i in range(max(0, a - AROUND + 1), min(len(at), b + AROUND)):
            cost[i] = math.inf if stay[at[i]] else without(i)[0]
    return Fit(np.array(at), np.array(v), np.array(d))


def _pinned(t, Y, at, exact, va, da, vb, db) -> Fit:
    """As :func:`_solve`, with the first and last key's value and speed given."""
    K = len(at)
    if K == 2:
        return Fit(at, np.stack([va, vb]), np.stack([da, db]))
    base = Fit(at, np.zeros((K, Y.shape[1])), np.zeros((K, Y.shape[1])))
    base.v[0], base.d[0], base.v[-1], base.d[-1] = va, da, vb, db
    tk = np.asarray(t, float)[at]
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, K - 2)
    h = tk[i + 1] - tk[i]
    B = _basis((t - tk[i]) / h, h)
    M = np.zeros((len(t), 2 * K))
    for a in range(4):
        M[np.arange(len(t)), 2 * i + a] = B[a]
    free = np.arange(2, 2 * K - 2)
    A = M[:, free]
    r = Y - curve_of(t, base)
    G, b = A.T @ A, A.T @ r
    pin = np.zeros(len(free))
    pin[0::2] = exact[1:-1] * EXACT + 1e-9
    b[0::2] += pin[0::2, None] * Y[at[1:-1]]
    pin[1::2] = 1e-6 * np.gradient(tk)[1:-1] ** 2
    b[1::2] += pin[1::2, None] * np.gradient(Y, t, axis=0)[at[1:-1]]
    x = np.linalg.solve(G + np.diag(pin), b)
    return Fit(at, np.vstack([[va], x[0::2], [vb]]), np.vstack([[da], x[1::2], [db]]))


def fewer_by_count(t, Y, count: int, scale=1.0, can=None) -> Fit:
    """At most ``count`` keys, as near to ``Y`` as was found. ``scale``: what counts as equally far off in each channel."""
    count = max(2, int(count))
    lo, hi = 0.0, max(float((np.ptp(np.asarray(Y, float), axis=0) / scale).max()), 1e-9)
    best = fewer(t, Y, hi * np.asarray(scale, float) * 2.0, can=can)
    if len(best.at) > count:
        raise CleanError(f"at least {len(best.at)} keys are needed")
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        got = fewer(t, Y, mid * np.asarray(scale, float), can=can)
        if len(got.at) <= count:
            best, hi = got, mid
            if len(got.at) == count:
                break
        else:
            lo = mid
    return best


def needless(frames, Y, threshold) -> np.ndarray:
    """(N,) the keys that stay when those go whose value is that of the key before them and of the one after (Blender's Clean
    Keyframes): within ``threshold``. The first and last stay."""
    Y = np.asarray(Y, float)
    keep = np.ones(len(Y), bool)
    last = 0
    for i in range(1, len(Y) - 1):
        if (np.abs(Y[i] - Y[last]) <= threshold).all() and (np.abs(Y[i + 1] - Y[i]) <= threshold).all():
            keep[i] = False
        else:
            last = i
    return keep


def keys_of(t, fit: Fit, c: int, round_to: int = 7) -> list:
    """Channel ``c`` of a fit as Bezier keys with aligned handles; they play exactly the fitted curve."""
    from . import keys as K

    t = np.asarray(t, float)[fit.at]
    out = []
    for i, f in enumerate(t):
        left, right = (f - t[i - 1]) / 3.0 if i else 0.0, (t[i + 1] - f) / 3.0 if i + 1 < len(t) else 0.0
        left, right, s = left or right or 1.0, right or left or 1.0, float(fit.d[i, c])
        out.append(K.make(float(f), round(float(fit.v[i, c]), round_to), "bezier",
                          hl=[-left, -left * s], hr=[right, right * s], ht="aligned"))  # fmt: skip
    return out
