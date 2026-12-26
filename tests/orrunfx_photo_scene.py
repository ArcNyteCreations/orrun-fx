# SPDX-License-Identifier: GPL-3.0-or-later
"""Made-up land and a photo of it, taken by plain ray marching (not by orrunfx.photo.land), for the photo tools' tests."""

import numpy as np

from orrunfx.photo import lens

SIZE = (480, 320)
SPOT, WIDE = np.array([60.0, 90.0]), 40.0  # a red patch on the land


def hills(x, y):
    """Steep hills round a hollow with a level lake of radius 60 at (-90, 120)."""
    r = np.hypot(x, y)
    h = 0.0009 * r**2 + 18 * np.sin(x / 47.0 + 1.0) * np.cos(y / 61.0) + 12 * np.sin(x / 19.0 + y / 33.0) * np.clip(r / 300.0, 0, 1)
    d = np.hypot(x + 90, y - 120)
    t = np.clip((d - 60) / 40, 0, 1)
    return np.where(d < 60, 5.0, 5.0 + (np.maximum(h, 5.0) - 5.0) * t * t * (3 - 2 * t) + 4.0 * t)


BOX = (-500.0, -500.0, 500.0, 500.0)
TRUE = lens.PhotoCamera(SIZE, np.array([30.0, -180.0, float(hills(30.0, -180.0)) + 30.0]),
                        lens.looking([30, -180, 60], [-10, 60, 66], roll=1.5), 1.25)


def shoot(cam=TRUE):
    """The photo (h, w, 3): sky blue, land green to grey, the patch red, the lake teal. March and bisect."""
    w, h = cam.size
    X, Y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = cam.rays(np.stack([X.ravel(), Y.ravel()], 1))
    t = np.zeros(len(d))
    hit = np.zeros(len(d), bool)
    last = np.zeros(len(d))
    for s in np.arange(1.5, 900.0, 1.5):
        go = ~hit
        p = cam.eye + d[go] * s
        on = (p[:, 2] < hills(p[:, 0], p[:, 1])) & (np.abs(p[:, 0]) < 500) & (np.abs(p[:, 1]) < 500)
        i = np.flatnonzero(go)[on]
        hit[i], t[i], last[i] = True, s, s - 1.5
    for _ in range(12):
        m = 0.5 * (t + last)
        p = cam.eye + d * m[:, None]
        under = p[:, 2] < hills(p[:, 0], p[:, 1])
        t, last = np.where(under, m, t), np.where(under, last, m)
    p = cam.eye + d * t[:, None]
    img = np.tile(np.array([90, 150, 230], float), (len(d), 1))
    img[hit] = np.stack([70 + 30 * np.sin(p[hit, 0] / 9), 110 + 20 * np.cos(p[hit, 1] / 7), np.full(hit.sum(), 60.0)], 1)
    img[hit & (np.hypot(p[:, 0] + 90, p[:, 1] - 120) < 60)] = [20, 200, 190]
    img[hit & (np.hypot(*(p[:, :2] - SPOT).T) < WIDE)] = [220, 30, 30]
    return img.reshape(h, w, 3).astype(np.uint8), p.reshape(h, w, 3), hit.reshape(h, w)
