# SPDX-License-Identifier: GPL-3.0-or-later
"""Linear-elastic FEM on tetrahedra: element stiffness in numpy, assembly in SciPy.

Two element orders:

* ``order=2`` (default): quadratic 10-node tets, 4-point quadrature, consistent
  mass. Bends well even with one or two elements through a thin plate, so
  plates, panels and shells ring at the right pitch.
* ``order=1``: linear 4-node tets with lumped mass. Cheap and fine for chunky
  solids; far too stiff for thin parts (a 4 mm plate rings 2x too high).

For shape-function gradients ``g_a``, the isotropic stiffness block between
nodes a and b at a quadrature point is
``lam * g_a[i] g_b[j] + mu * g_a[j] g_b[i] + mu * (g_a . g_b) delta_ij``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
import scipy.sparse as sp

from .tetmesh import TetMesh

# edges of a tet in the order of P2 nodes 4..9
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_QA, _QB = 0.5854101966249685, 0.1381966011250105  # degree-2 rule, 4 points, weight 1/4 each


@dataclass
class FEMSystem:
    K: sp.csr_matrix  # (3N, 3N) N/m
    M: sp.csr_matrix  # (3N, 3N) kg
    nodes: np.ndarray  # (N, 3) positions: the mesh vertices first, then edge midpoints
    elements: np.ndarray  # (m, 4 or 10) node ids
    volumes: np.ndarray  # (m,)
    order: int

    @property
    def mass(self) -> float:
        return float(self.M.sum() / 3.0)


def _stiffness(mesh: TetMesh, mu: float, lam: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """(m, 3k, 3k) element stiffness and (m,) volumes."""
    x = mesh.vertices[mesh.tets].astype(np.float64)
    edges = np.swapaxes(x[:, 1:] - x[:, :1], 1, 2)
    vol = np.linalg.det(edges) / 6.0
    if np.any(vol <= 0) or not np.all(np.isfinite(vol)):
        raise ValueError("mesh has inverted or flat tetrahedra")
    inv = np.linalg.inv(edges)
    g = np.concatenate([-inv.sum(1, keepdims=True), inv], 1)  # gradients of the barycentric coordinates
    m, k = len(x), 4 if order == 1 else 10
    ke = np.zeros((m, k, 3, k, 3))
    same = np.arange(3)
    for q in range(1 if order == 1 else 4):
        if order == 1:
            grad, w = g, vol
        else:
            at = np.full(4, _QB)
            at[q] = _QA
            grad = np.concatenate([(4.0 * at - 1.0)[:, None] * g, *(4.0 * (at[i] * g[:, [j]] + at[j] * g[:, [i]]) for i, j in EDGES)], 1)
            w = 0.25 * vol
        flat = grad.reshape(m, -1)
        both = ((w[:, None] * flat)[:, :, None] * flat[:, None, :]).reshape(m, k, 3, k, 3)
        ke += lam * both + mu * np.swapaxes(both, 2, 4)
        ke[:, :, same, :, same] += mu * np.einsum("maibi->mab", both)[None]
    return ke.reshape(m, 3 * k, 3 * k), vol


def _reference_mass_p2() -> np.ndarray:
    """Exact integral of N_a N_b over a tet, divided by its volume (10x10)."""
    # N as polynomials in barycentric coordinates: dict {exponent tuple: coefficient}
    def mono(e):
        return {tuple(e): 1.0}

    def mul(p, q):
        out = {}
        for ea, ca in p.items():
            for eb, cb in q.items():
                e = tuple(x + y for x, y in zip(ea, eb))
                out[e] = out.get(e, 0.0) + ca * cb
        return out

    lam = [mono([int(k == i) for k in range(4)]) for i in range(4)]
    N = [{**{e: 2 * c for e, c in mul(lam[i], lam[i]).items()}, **{tuple(int(k == i) for k in range(4)): -1.0}}
         for i in range(4)]  # fmt: skip
    N += [{e: 4 * c for e, c in mul(lam[i], lam[j]).items()} for i, j in EDGES]

    def integral(p):  # over a tet of volume 1: a!b!c!d! 3! / (a+b+c+d+3)!
        return sum(c * np.prod([factorial(k) for k in e]) * 6.0 / factorial(sum(e) + 3) for e, c in p.items())

    return np.array([[integral(mul(N[a], N[b])) for b in range(10)] for a in range(10)])


_MREF_P2 = _reference_mass_p2()


def _p2_nodes(mesh: TetMesh) -> tuple[np.ndarray, np.ndarray]:
    t = mesh.tets.astype(np.int64)
    e = np.concatenate([t[:, [i, j]] for i, j in EDGES])
    e.sort(axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    nv = len(mesh.vertices)
    edge_ids = nv + inv.reshape(6, -1).T  # (m, 6)
    nodes = np.concatenate([mesh.vertices, mesh.vertices[uniq].mean(1)])
    return nodes, np.concatenate([t, edge_ids], 1)


def _scatter(blocks: np.ndarray, elements: np.ndarray, ndof: int) -> sp.csr_matrix:
    npe = elements.shape[1] * 3
    dof = (3 * elements[:, :, None] + np.arange(3)[None, None, :]).reshape(-1, npe)
    rows = np.repeat(dof, npe, axis=1).ravel()
    cols = np.tile(dof, (1, npe)).ravel()
    return sp.coo_matrix((blocks.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()


def assemble(mesh: TetMesh, mu: float, lam: float, density: float, order: int = 2) -> FEMSystem:
    """Global stiffness and mass for ``mesh``."""
    if order not in (1, 2):
        raise ValueError("element order must be 1 or 2")
    if len(mesh.tets) == 0:
        raise ValueError("mesh has no tetrahedra")
    ke, v = _stiffness(mesh, mu, lam, order)
    nodes, elements = (mesh.vertices, mesh.tets.astype(np.int64)) if order == 1 else _p2_nodes(mesh)
    ndof = 3 * len(nodes)
    K = _scatter(ke, elements, ndof)
    if order == 1:
        node_mass = np.zeros(len(nodes))
        np.add.at(node_mass, elements.ravel(), np.repeat(density * v / 4.0, 4))
        M = sp.diags(np.repeat(node_mass, 3)).tocsr()
    else:
        me = density * v[:, None, None] * np.kron(_MREF_P2, np.eye(3))[None]
        M = _scatter(me, elements, ndof)
    return FEMSystem(K, M, nodes, elements, v, order)


__all__ = ["FEMSystem", "assemble", "EDGES"]
