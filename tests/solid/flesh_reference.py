# SPDX-License-Identifier: GPL-3.0-or-later
"""A second, separate solver for the same equations: numpy + scipy sparse Newton in double precision, run to
convergence. Slow; only for checking the GPU solver on small meshes (no contact)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl


class Reference:
    def __init__(self, m):
        self.x, self.v = m.x.astype(np.float64), np.zeros((m.n, 3))
        self.mass, self.tet, p, q = m.mass.astype(np.float64), m.tet, m.tet_p.astype(np.float64), m.tet_f.astype(np.float64)
        Di = p[:, :9].reshape(-1, 3, 3)
        self.B = np.concatenate([-Di.sum(1, keepdims=True), Di], 1)  # dF = sum x_c B_c
        self.vol, self.mu, self.k = p[:, 9], p[:, 10], p[:, 10] + p[:, 11]
        self.alpha = 1 + self.mu / self.k
        self.d, self.act_k, self.l0, self.pas, self.group = q[:, :3], q[:, 3], q[:, 4], q[:, 5], q[:, 6].astype(int)
        self.act = np.zeros(self.group.max() + 1)
        self.g = np.asarray(m.gravity, np.float64)
        self.free = np.nonzero(self.mass > 0)[0]

    def parts(self, x):
        F = np.einsum("tci,tcj->tij", x[self.tet], self.B)
        J = np.linalg.det(F)
        Fd = np.einsum("tij,tj->ti", F, self.d)
        l = np.maximum(np.linalg.norm(Fd, axis=1), 1e-9)
        a = self.act_k * self.act[self.group]
        s, u = np.maximum(l - self.l0, 0), np.maximum(l - 1, 0)
        return F, J, Fd, l, a, s, u

    def energy(self, x, y, h):
        F, J, _, _, a, s, u = self.parts(x)
        W = 0.5 * self.mu * ((F**2).sum((1, 2)) - 3) + 0.5 * self.k * (J - self.alpha) ** 2 + 0.5 * a * s * s + 0.5 * self.pas * u * u
        return (self.vol * W).sum() + 0.5 / h**2 * (self.mass[:, None] * (x - y) ** 2).sum()

    def gradient(self, x, y, h, hess=False):
        F, J, Fd, l, a, s, u = self.parts(x)
        c = np.stack([np.cross(F[:, :, 1], F[:, :, 2]), np.cross(F[:, :, 2], F[:, :, 0]), np.cross(F[:, :, 0], F[:, :, 1])], 2)
        n, T = Fd / l[:, None], a * s + self.pas * u
        P = self.mu[:, None, None] * F + (self.k * (J - self.alpha))[:, None, None] * c + T[:, None, None] * n[:, :, None] * self.d[:, None, :]
        g = np.zeros_like(x)
        np.add.at(g, self.tet, self.vol[:, None, None] * np.einsum("tij,tcj->tci", P, self.B))
        g += self.mass[:, None] / h**2 * (x - y)
        if not hess:
            return g
        C = np.einsum("tij,tcj->tci", c, self.B)
        bd = np.einsum("tcj,tj->tc", self.B, self.d)
        K = a * (s > 0) + self.pas * (u > 0)
        nn = n[:, :, None] * n[:, None, :]
        fib = (K - T / l)[:, None, None] * nn + (T / l)[:, None, None] * np.eye(3)
        H = np.einsum("t,tcj,tej->tce", self.mu, self.B, self.B)[:, :, None, :, None] * np.eye(3)[None, None, :, None, :]
        H = H + self.k[:, None, None, None, None] * C[:, :, :, None, None] * C[:, None, None, :, :]
        H = H + (bd[:, :, None] * bd[:, None, :])[:, :, None, :, None] * fib[:, None, :, None, :]
        H = (self.vol[:, None, None, None, None] * H).reshape(len(self.tet), 12, 12)
        dof = (3 * self.tet[:, :, None] + np.arange(3)).reshape(-1, 12)
        A = sp.csr_matrix((H.ravel(), (np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel())), (3 * len(x),) * 2)
        return g, A + sp.diags(np.repeat(self.mass / h**2, 3))

    def step(self, h, kinematic, tol=1e-7, most=60):
        """One implicit Euler step to convergence (largest node move below ``tol`` metres). Returns Newton steps."""
        y = self.x + h * self.v + h * h * self.g
        x = y.copy()
        still = self.mass == 0
        x[still] = y[still] = kinematic[still]
        dof = (3 * self.free[:, None] + np.arange(3)).ravel()
        for it in range(most):
            g, A = self.gradient(x, y, h, True)
            d = np.zeros(x.size)
            d[dof] = sl.spsolve(A[dof][:, dof].tocsc(), -g.ravel()[dof], permc_spec="COLAMD") if len(dof) < 3000 else \
                sl.cg(A[dof][:, dof], -g.ravel()[dof], rtol=1e-6, maxiter=4000, M=sp.diags(1 / A.diagonal()[dof]))[0]
            d = d.reshape(-1, 3)
            e0, t = self.energy(x, y, h), 1.0
            while t > 1e-6 and self.energy(x + t * d, y, h) > e0:
                t *= 0.5
            x = x + (t * d if t > 1e-6 else 0)
            if np.abs(t * d).max() < tol:
                break
        self.v, self.x = (x - self.x) / h, x
        return it + 1
