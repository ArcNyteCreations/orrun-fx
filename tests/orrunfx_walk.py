# SPDX-License-Identifier: GPL-3.0-or-later
"""Our own walking rig: test clips for retargeting (anatomical rig A8), so its gates need no outside mocap.

``walk(lim)`` makes any legged character walk straight ahead (-Y), optionally turning: each foot is planted for the
stance share of its cycle and swings in an arc to its next plant, the pelvis moves at a steady speed with a small
bob, and the control rig (``control.solve``) poses the legs inside the joint limits. Legs in pairs alternate (left
and right half a cycle apart); a second pair follows a quarter cycle behind (a four-legged walk).

``clip_of(lim, walk)`` writes the result as a BVH ``Clip`` (Z up, metres), so a generated walk also tests the
BVH reader and writer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orrunfx.character.core.rig import control
from orrunfx.character.core.rig.bvh import Clip, Motion
from orrunfx.character.core.rig.retarget import _dof_chain, _rz, limbs_of, pelvis_drop, pelvis_of


@dataclass
class Walk:
    q: np.ndarray  # (F, D)
    root: np.ndarray  # (F, 3)
    yaw: np.ndarray  # (F,) degrees
    motion: Motion
    plants: dict[str, np.ndarray]  # limb key -> (F,) True while the foot is planted (by construction)


def walk(lim, frames: int = 90, fps: float = 30.0, cycle: float = 1.0, stride: float | None = None,
         duty: float = 0.6, lift: float | None = None, turn: float = 0.0, iters: int = 12) -> Walk:  # fmt: skip
    """A walk of ``frames`` frames. ``cycle`` seconds per step cycle, ``stride`` metres per cycle (default 0.9 x
    leg length), ``duty`` share of the cycle each foot is planted, ``lift`` swing height (default 0.1 x leg),
    ``turn`` degrees of heading change per second (a curved path)."""
    rest = lim.world(np.zeros((1, lim.D)))[1][0]
    limbs = [lb for lb in limbs_of(list(lim.sk.joints), lim.parents, rest) if lb.kind == "leg"]
    leg = float(np.mean([lb.length for lb in limbs]))
    stride = 0.9 * leg if stride is None else stride
    lift = 0.1 * leg if lift is None else lift
    pel = pelvis_of(lim.parents, limbs)
    T = cycle * fps
    pairs = max(int(lb.key.split(".")[2]) for lb in limbs) + 1
    phase = {}
    for lb in limbs:
        k = int(lb.key.split(".")[2])
        phase[lb.key] = ((0.0 if lb.side == "L" else 0.5) + (0.25 * k if pairs == 2 else 0.5 * (k % 2))) % 1.0
    # path: arc length s(t) = stride * t / T along a heading turning at `turn` deg/s
    t_all = np.arange(frames) / T
    yaw = np.radians(turn) * np.arange(frames) / fps

    def path(s_cycles: np.ndarray) -> np.ndarray:
        """World point at s_cycles cycles of travel along the (turning) path, for the body's centre line."""
        s = np.atleast_1d(s_cycles) * stride
        if abs(turn) < 1e-9:
            return np.stack([np.zeros_like(s), -s, np.zeros_like(s)], 1)
        k = np.radians(turn) * T / fps / stride  # curvature: heading change per metre
        a = k * s
        return np.stack([(1.0 - np.cos(a)) / k * -1.0, -np.sin(a) / k, np.zeros_like(s)], 1)

    def heading(s_cycles):
        return np.radians(turn) * np.atleast_1d(s_cycles) * T / fps

    plants = {lb.key: np.zeros(frames, bool) for lb in limbs}
    feet = {lb.key: np.zeros((frames, 3)) for lb in limbs}
    tips = {lb.key: np.zeros((frames, 3)) for lb in limbs}
    for lb in limbs:
        off_e = rest[lb.effector] - rest[pel]
        off_e[2] = rest[lb.effector, 2]
        off_t = rest[lb.tip] - rest[pel]
        off_t[2] = rest[lb.tip, 2]
        for f in range(frames):
            tau = t_all[f] + phase[lb.key]
            n, u = np.floor(tau), tau - np.floor(tau)
            plant = n + duty / 2.0 - phase[lb.key]  # travel (cycles) where this stance's foot sits under the hip
            if u < duty:
                s_at, h = plant, 0.0
                plants[lb.key][f] = True
            else:
                w = (u - duty) / (1.0 - duty)
                s_at, h = plant + 0.5 * (1.0 - np.cos(np.pi * w)), lift * np.sin(np.pi * w)
            c, a = path(s_at)[0], heading(s_at)[0]
            R = _rz(a)
            feet[lb.key][f] = c + R @ off_e + np.array([0.0, 0.0, h])
            tips[lb.key][f] = c + R @ off_t + np.array([0.0, 0.0, h])
    centre = path(t_all)
    bob = -0.015 * leg * np.cos(4.0 * np.pi * t_all)
    root = centre + np.stack([np.zeros(frames), np.zeros(frames), bob], 1)
    hips = np.stack([np.stack([root[f] + _rz(yaw[f]) @ rest[lb.joints[0]] for lb in limbs]) for f in range(frames)])
    reach_ = np.array([np.linalg.norm(rest[lb.joints[0]] - rest[lb.effector]) for lb in limbs])
    root[:, 2] -= pelvis_drop(hips, np.stack([feet[lb.key] for lb in limbs], 1), reach_)
    chains = {lb.key: _dof_chain(lim, lb) for lb in limbs}
    goals, cols = [], []
    for lb in limbs:
        ce, ct = chains[lb.key]
        goals.append(control.Goal(lim.sk.joints[lb.effector], (0.0, 0.0, 0.0), chain=ce))
        cols.append(feet[lb.key])
        if ct > ce:
            goals.append(control.Goal(lim.sk.joints[lb.tip], (0.0, 0.0, 0.0), chain=ct, weight=0.3))
            cols.append(tips[lb.key])
    Rinv = np.stack([_rz(-a) for a in yaw])
    tg = np.stack([np.einsum("fab,fb->fa", Rinv, c - root) for c in cols], 1)
    Q, _err = control.solve_frames(lim, goals, tg, iters=iters * 4)
    _, t = lim.world(Q)
    R = np.stack([_rz(a) for a in yaw])
    pos = np.einsum("fab,fjb->fja", R, t) + root[:, None, :]
    motion = Motion(list(lim.sk.joints), np.asarray(lim.parents), rest, pos, fps)
    return Walk(Q, root, np.degrees(yaw), motion, plants)


def _euler_zyx(R: np.ndarray) -> np.ndarray:
    """(N, 3, 3) -> (N, 3) degrees (z, y, x) with R = Rz Ry Rx."""
    y = -np.arcsin(np.clip(R[:, 2, 0], -1.0, 1.0))
    x = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    z = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return np.degrees(np.stack([z, y, x], 1))


def clip_of(lim, q: np.ndarray, root: np.ndarray, yaw: np.ndarray, fps: float) -> Clip:
    """A posed character's frames as a BVH clip (Z up, metres): the root joint carries the root track."""
    Rw, _ = lim.world(np.asarray(q, np.float64))
    J = lim.J
    names = list(lim.sk.joints)
    parents = [int(p) for p in lim.parents]
    offsets = lim.rest_local[:, :3, 3].copy()
    cols = []
    channels = []
    Ry = np.stack([_rz(np.radians(a)) for a in yaw])
    for j in range(J):
        p = parents[j]
        Rl = Rw[:, j] if p < 0 else np.einsum("fba,fbc->fac", Rw[:, p], Rw[:, j])
        if p < 0:
            Rl = Ry @ Rl
            pos = root + np.einsum("fab,b->fa", Ry, offsets[j]) - offsets[j]
            channels.append(["Xposition", "Yposition", "Zposition", "Zrotation", "Yrotation", "Xrotation"])
            cols.append(np.concatenate([pos, _euler_zyx(Rl)], 1))
        else:
            channels.append(["Zrotation", "Yrotation", "Xrotation"])
            cols.append(_euler_zyx(Rl))
    return Clip(names, parents, offsets, channels, np.concatenate(cols, 1), 1.0 / fps, [False] * J)


__all__ = ["Walk", "clip_of", "walk"]
