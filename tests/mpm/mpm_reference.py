# SPDX-License-Identifier: GPL-3.0-or-later
"""A second method for the MPM kernels: the same substep written in plain numpy (float64, a dense grid, numpy's
SVD), from the papers rather than from the shader. tests/mpm/test_core.py runs both on small scenes and wants the
same particles; a slip in either one (a stencil offset, a stress sign, a return mapping) shows up as a mismatch.
Covers what a small CPU run can: every material, gravity, the domain's sides, the ground and oriented boxes with
reaction impulses (field bricks and skin meshes are checked on their own)."""

from __future__ import annotations

import math

import numpy as np


def _svd(F):
    U, s, Vt = np.linalg.svd(F)
    return U, s, Vt.T


def kirchhoff(rec, F, pl):
    kind = int(rec[0])
    mu, lam = rec[1], rec[2]
    eye = np.eye(3)
    if kind == 3:
        J = np.linalg.det(F)
        b = F @ F.T * max(abs(J), 1e-6) ** (-2.0 / 3.0)
        return 0.5 * rec[8] * (J * J - 1) * eye + mu * (b - np.trace(b) / 3 * eye)
    U, s, V = _svd(F)
    if kind == 2:
        e = np.log(np.maximum(np.abs(s), 1e-4))
        return U @ np.diag(2 * mu * e + lam * e.sum()) @ U.T
    if kind == 1:
        h = min(max(math.exp(rec[10] * (1 - pl[0])), rec[12]), rec[11])
        mu, lam = mu * h, lam * h
    J = np.prod(s) * np.sign(np.linalg.det(U) * np.linalg.det(V))
    R = U @ V.T
    return 2 * mu * (F - R) @ F.T + lam * (J - 1) * J * eye


def plasticity(rec, F, pl, dt):
    kind = int(rec[0])
    if kind == 0:
        return F, pl
    U, s, V = _svd(F)
    if kind == 1:
        c = np.clip(s, 1 - rec[8], 1 + rec[9])
        return U @ np.diag(c) @ V.T, (pl[0] * np.prod(s) / np.prod(c), pl[1])
    mu, lam = rec[1], rec[2]
    if kind == 2:
        e = np.log(np.maximum(np.abs(s), 1e-4))
        tr = e.sum() + pl[0]
        eh = e - e.sum() / 3
        en = np.linalg.norm(eh) + 1e-20
        if tr >= 0:
            return U @ V.T, (tr, pl[1])
        dg = en + (3 * lam + 2 * mu) / (2 * mu) * tr * rec[8]
        h = e - dg / en * eh if dg > 0 else e
        return U @ np.diag(np.exp(h)) @ V.T, (0.0, pl[1])
    J = np.prod(s)
    be = s * s * J ** (-2.0 / 3.0)
    ie = be.mean()
    sd = mu * (be - ie)
    sn = np.linalg.norm(sd)
    k = math.sqrt(2.0) * rec[9]
    if sn <= k:
        return F, pl
    c, eta, n = 2 * mu * ie * dt, max(rec[10], 1e-6), rec[11]
    if abs(n - 1) < 1e-4:
        x = k + (sn - k) / (1 + c / eta)
    else:
        lo, hi = k, sn
        for _ in range(60):
            x = 0.5 * (lo + hi)
            if x + c * (max(x - k, 0) / eta) ** (1 / n) - sn > 0:
                hi = x
            else:
                lo = x
        x = 0.5 * (lo + hi)
    sv = np.sqrt(np.maximum(sd * (x / sn) / mu + ie, 1e-6))
    sv *= (J / np.prod(sv)) ** (1 / 3)
    return U @ np.diag(sv) @ V.T, pl


def _quat_rot(q, v):
    u, w = q[:3], q[3]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def _collide(v, vc, n, mu):
    vr = v - vc
    vn = vr @ n
    if vn >= 0:
        return v
    vt = vr - vn * n
    lt = np.linalg.norm(vt)
    if mu < 0 or lt <= -mu * vn:
        vt = np.zeros(3)
    else:
        vt = vt * (1 + mu * vn / lt)
    return vt + vc


def _box_sdf(b, p):
    h = b[7:10]
    q = np.abs(p) - h
    out = np.linalg.norm(np.maximum(q, 0))
    inside = min(q.max(), 0.0)
    if out > 0:
        n = np.sign(p) * np.maximum(q, 0) / out
    else:
        a = int(np.argmax(q))
        n = np.zeros(3)
        n[a] = np.sign(p[a])
    return out + inside, n


class RefMpm:
    """The substep of mpm.slang on a dense grid of ``nn`` nodes from ``origin``."""

    def __init__(self, origin, dx, nn, mats, x, v, mat, plast, gravity, ground, ground_mu, wall_mu, boxes=None,
                 wall_hi=None):
        self.o, self.dx, self.nn = np.asarray(origin, float), float(dx), np.asarray(nn)
        self.whi = self.nn - 3 if wall_hi is None else np.asarray(wall_hi)  # first wall node above hi
        self.mats = np.asarray(mats, float)
        self.x, self.v = np.array(x, float), np.array(v, float)
        self.mat = np.asarray(mat, int)
        self.pl = np.array(plast, float)
        n = len(self.x)
        self.C = np.zeros((n, 3, 3))
        self.F = np.tile(np.eye(3), (n, 1, 1))
        self.g = np.asarray(gravity, float)
        self.ground, self.gmu, self.wmu = ground, ground_mu, wall_mu
        self.boxes = np.zeros((0, 24)) if boxes is None else np.asarray(boxes, float)
        self.box_imp = np.zeros((len(self.boxes), 6))

    def _stencil(self, x):
        g = (x - self.o) / self.dx
        base = np.floor(g - 0.5).astype(int)
        fx = g - base
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        return base, fx, w

    def step(self, dt):
        dx, inv = self.dx, 1.0 / self.dx
        m_g = np.zeros(tuple(self.nn))
        p_g = np.zeros(tuple(self.nn) + (3,))
        for i in range(len(self.x)):
            rec = self.mats[self.mat[i]]
            mass, vol = rec[3], rec[4]
            tau = kirchhoff(rec, self.F[i], self.pl[i])
            aff = -dt * vol * 4 * inv * inv * tau + mass * self.C[i]
            base, fx, w = self._stencil(self.x[i])
            for c in range(27):
                o = np.array([c % 3, (c // 3) % 3, c // 9])
                wt = w[o[0]][0] * w[o[1]][1] * w[o[2]][2]
                dpos = (o - fx) * dx
                node = tuple(base + o)
                m_g[node] += wt * mass
                p_g[node] += wt * (mass * self.v[i] + aff @ dpos)
        vg = np.zeros_like(p_g)
        idx = np.argwhere(m_g > 0)
        for node in idx:
            t = tuple(node)
            m = m_g[t]
            v = p_g[t] / m + dt * self.g
            pos = self.o + node * dx
            for a in range(3):
                e = np.zeros(3)
                e[a] = 1
                if node[a] < 3:
                    v = _collide(v, np.zeros(3), e, self.wmu)
                if node[a] >= self.whi[a]:
                    v = _collide(v, np.zeros(3), -e, self.wmu)
            if self.ground is not None and pos[2] < self.ground + 0.5 * dx:
                v = _collide(v, np.zeros(3), np.array([0, 0, 1.0]), self.gmu)
            for k, b in enumerate(self.boxes):
                c, q = b[0:3], b[3:7]
                r = pos - c
                d, nl = _box_sdf(b, _quat_rot(np.array([-q[0], -q[1], -q[2], q[3]]), r))
                if d < 0:
                    vc = b[10:13] + np.cross(b[13:16], r)
                    v1 = _collide(v, vc, _quat_rot(q, nl), b[16])
                    imp = m * (v - v1)
                    v = v1
                    if b[19] > 0.5:
                        self.box_imp[k] += np.concatenate([imp, np.cross(r, imp)])
            vg[t] = v
        for i in range(len(self.x)):
            base, fx, w = self._stencil(self.x[i])
            v = np.zeros(3)
            B = np.zeros((3, 3))
            for c in range(27):
                o = np.array([c % 3, (c // 3) % 3, c // 9])
                wt = w[o[0]][0] * w[o[1]][1] * w[o[2]][2]
                gv = vg[tuple(base + o)]
                dpos = (o - fx) * dx
                v += wt * gv
                B += wt * np.outer(gv, dpos)
            self.C[i] = 4 * inv * inv * B
            x = self.x[i] + dt * v
            lo = self.o + dx
            hi = self.o + (self.nn - 2) * dx
            for a in range(3):
                if x[a] < lo[a]:
                    x[a], v[a] = lo[a], max(v[a], 0)
                if x[a] > hi[a]:
                    x[a], v[a] = hi[a], min(v[a], 0)
            self.x[i], self.v[i] = x, v
            F = (np.eye(3) + dt * self.C[i]) @ self.F[i]
            self.F[i], pl = plasticity(self.mats[self.mat[i]], F, self.pl[i], dt)
            self.pl[i] = pl
