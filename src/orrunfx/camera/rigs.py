# SPDX-License-Identifier: GPL-3.0-or-later
"""How a camera moves on its rig, in its operator's hands and near a crash.

Every function takes the whole shot as arrays, one row a frame, and is causal: a frame depends on the frames before it and
never on later ones, so a longer shot leaves its start as it was. Springs step at a fixed :data:`SUB` of a frame, so a
frame comes out the same whichever frame is asked for."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

SUB = 8  # spring steps a frame
SHAKES = {"handheld_still": "closeup", "handheld_gentle": "wedding", "handheld_restless": "zeek", "walking": "walk", "running": "run",
          "searching": "investigation", "car": "car_window", "rough_road": "bike_on_gravel", "spaceship": "spaceship"}  # fmt: skip
SHAKE_FPS = 24.0
FULL_FOV = math.radians(39.6)  # a 50 mm lens on full frame: what the recorded shakes look right at


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ease(x, kind: str):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    if kind == "linear":
        return x
    if kind == "ease in":
        return x * x
    if kind == "ease out":
        return 1.0 - (1.0 - x) ** 2
    return smooth(x)


def spring(goal: np.ndarray, seconds: np.ndarray, damping: np.ndarray, fps: float) -> np.ndarray:
    """(N, D) follows ``goal`` like a weight on a damped spring that takes about ``seconds`` (N,) to catch up; ``damping``
    (N,) 1 arrives without passing, less swings past. Each step is the exact answer for a goal that moves evenly, so no
    setting makes it blow up."""
    goal = np.asarray(goal, float)
    x, v = goal[0].copy(), np.zeros(goal.shape[1])
    out = np.empty_like(goal)
    out[0] = x
    h = 1.0 / (fps * SUB)
    for i in range(1, len(goal)):
        s = float(seconds[i])
        if s <= 1e-6:
            x, v = goal[i].copy(), (goal[i] - goal[i - 1]) * fps
            out[i] = x
            continue
        w, z = 4.0 / s, min(max(float(damping[i]), 0.05), 1.0)
        a, b, c, d = _step(w, z, h)
        rate = (goal[i] - goal[i - 1]) * fps
        lag = 2.0 * z / w * rate  # behind an evenly moving goal by this much, in the long run
        for k in range(1, SUB + 1):
            g0 = goal[i - 1] + (goal[i] - goal[i - 1]) * ((k - 1) / SUB)
            g1 = goal[i - 1] + (goal[i] - goal[i - 1]) * (k / SUB)
            e, u = x - (g0 - lag), v - rate
            x, v = g1 - lag + a * e + b * u, rate + c * e + d * u
        out[i] = x
    return out


def _step(w: float, z: float, h: float) -> tuple[float, float, float, float]:
    """The damped spring's exact step: (e, u) after ``h`` seconds from (e, u)."""
    if z > 0.9999:
        q = math.exp(-w * h)
        return q * (1.0 + w * h), q * h, -q * w * w * h, q * (1.0 - w * h)
    wd = w * math.sqrt(1.0 - z * z)
    q, c, s = math.exp(-z * w * h), math.cos(wd * h), math.sin(wd * h)
    return q * (c + z * w / wd * s), q * s / wd, -q * w * w / wd * s, q * (c - z * w / wd * s)


def later(x: np.ndarray, seconds: np.ndarray, fps: float) -> np.ndarray:
    """``x`` as it was ``seconds`` (N,) ago (its first row before that)."""
    at = np.maximum(np.arange(len(x)) - np.asarray(seconds, float) * fps, 0.0)
    i = np.floor(at).astype(int)
    t = (at - i)[:, None]
    return (1.0 - t) * x[i] + t * x[np.minimum(i + 1, len(x) - 1)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame(eye, target, roll) -> np.ndarray:
    """(N, 3, 3) world matrices (right, up, back as columns) of cameras that look at ``target``, level, then rolled by
    ``roll`` (N,) radians. Straight up or down keeps the side it had."""
    back = unit(np.asarray(eye, float) - np.asarray(target, float))
    right = np.cross(np.array([0.0, 0.0, 1.0]), back)
    size = np.linalg.norm(right, axis=1)
    last = np.array([1.0, 0.0, 0.0])
    for i in np.flatnonzero(size < 1e-5) if (size < 1e-5).any() else ():
        right[i] = right[i - 1] if i and size[i - 1] >= 1e-5 else last
    right = unit(right)
    up = np.cross(back, right)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    return np.stack([c * right + s * up, c * up - s * right, back], -1)


def euler(e) -> np.ndarray:
    """(N, 3, 3) from XYZ Euler angles (N, 3) in radians: about x first."""
    cx, cy, cz = np.cos(e).T
    sx, sy, sz = np.sin(e).T
    return np.stack([np.stack([cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz], -1),
                     np.stack([cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz], -1),
                     np.stack([-sy, sx * cy, cx * cy], -1)], 1)


# -- the operator ----------------------------------------------------------------------------------------------------
def operate(eye, aim, seen, fov, aspect, p: dict, fps: float) -> np.ndarray:
    """(N, 3) points to look at, for an operator who keeps ``seen`` (N, 3) in the picture. ``aim``: where the camera would
    look without one. ``p``: arrays delay, speed (seconds to catch up), overshoot, at_x, at_y (-1..1 of the half picture),
    dead (share of the half picture), lead (seconds), amount."""
    eye, seen = np.asarray(eye, float), np.asarray(seen, float)
    n = len(eye)
    pace = np.vstack([np.zeros(3), np.diff(seen, axis=0) * fps])
    pace = spring(pace, np.full(n, 0.4), np.ones(n), fps)
    want = later(seen, p["delay"], fps) + pace * p["lead"][:, None]
    dist = np.linalg.norm(want - eye, axis=1)
    d = unit(want - eye)
    t = np.tan(0.5 * fov)
    # turn away from the pick so that it sits at (at_x, at_y) of the picture
    m = frame(eye, eye + d, np.zeros(n))
    off = -(p["at_x"] * t * aspect)[:, None] * m[:, :, 0] - (p["at_y"] * t)[:, None] * m[:, :, 1]
    goal = unit(d + off)
    first = unit(np.asarray(aim, float) - eye)
    dead = p["dead"] * np.arctan(t)
    held = np.empty_like(goal)
    held[0] = goal[0]
    for i in range(1, n):  # inside the dead zone the operator lets it wander
        a = math.acos(float(np.clip(held[i - 1] @ goal[i], -1.0, 1.0)))
        held[i] = goal[i] if dead[i] <= 0.0 or a < 1e-9 else unit(held[i - 1] + (goal[i] - held[i - 1]) * max(0.0, 1.0 - dead[i] / a))
    # the spring runs on yaw and pitch, unwrapped, so a pan is level and a turn past the back goes on
    yaw, pitch = np.unwrap(np.arctan2(held[:, 1], held[:, 0])), np.arcsin(np.clip(held[:, 2], -1.0, 1.0))
    a = spring(np.stack([yaw, pitch], 1), p["speed"], 1.0 - 0.8 * p["overshoot"], fps)
    y, q = a[:, 0], np.clip(a[:, 1], -1.5700, 1.5700)
    look = np.stack([np.cos(y) * np.cos(q), np.sin(y) * np.cos(q), np.sin(q)], 1)
    look = unit(first + (look - first) * p["amount"][:, None])
    return eye + look * dist[:, None]


# -- shakes ----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def recorded() -> dict[str, np.ndarray]:
    """Recorded camera shakes (N, 6): metres along the camera's x, y, z, then radians about them, 24 a second, each a loop.
    The Camera Shakify data (CC0, github.com/EatTheFuture/camera_shakify), centred on zero with its loop closed."""
    with np.load(Path(__file__).parent / "data" / "shakes.npz") as z:
        return {k: np.asarray(z[k], np.float64) for k in z.files}


def _cubic(a: np.ndarray, at: np.ndarray) -> np.ndarray:
    """A looping track (L, D) at ``at`` (N,), through its samples (Catmull-Rom)."""
    i = np.floor(at).astype(int)
    t = (at - i)[:, None]
    p0, p1, p2, p3 = (a[(i + k) % len(a)] for k in (-1, 0, 1, 2))
    return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))


def shake(kind: str, seconds: np.ndarray, seed: int) -> np.ndarray:
    """(N, 6) a recorded shake at ``seconds`` of its own time. Past the recording's end it goes on from another place in it,
    blended over a second, so a long shot never repeats itself."""
    a = recorded()[SHAKES[kind]]
    at = np.asarray(seconds, float) * SHAKE_FPS
    n, blend = len(a), 24.0
    span = n - blend
    turn = np.floor(at / span).astype(int)
    into = at - turn * span

    def begin(k):
        return np.array([np.random.default_rng([int(seed), int(j) + 1_000_000]).uniform(0.0, n) if (j or seed) else 0.0 for j in k])

    now = _cubic(a, begin(turn) + into)
    w = smooth(into / blend)[:, None]
    if (w < 1.0).any():
        old = _cubic(a, begin(turn - 1) + into + span)
        first = (turn == 0)[:, None]
        now = np.where(first, now, old + (now - old) * w)
    return now


def thump(at: np.ndarray, seed) -> np.ndarray:
    """(N, 6) how a camera answers one blow of size 1 at time 0 (``at``: seconds since): a jolt that rings down. Three tones
    a direction, so no two blows look alike."""
    t = np.maximum(at, 0.0)[:, None]
    r = np.random.default_rng(seed)
    out = np.zeros((len(at), 6))
    for hz, share, fade in ((4.0, 0.6, 0.35), (9.0, 0.3, 0.2), (17.0, 0.15, 0.1)):
        f = hz * r.uniform(0.85, 1.15, 6)
        side = r.choice([-1.0, 1.0], 6) * r.uniform(0.5, 1.0, 6)
        out += share * side * np.sin(2.0 * math.pi * f * t) * np.exp(-t / fade)
    out *= at[:, None] >= 0.0
    return out * np.array([0.01, 0.015, 0.008, 0.012, 0.009, 0.006])
