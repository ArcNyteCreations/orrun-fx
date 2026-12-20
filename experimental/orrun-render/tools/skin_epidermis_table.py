# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``data/skin_epidermis.npz``: how a scattering epidermis slab passes light, for the skin model.

The epidermis is a slab of thickness 1 with isotropic scattering (reduced scattering optical thickness ``tau_s``) and
absorption (``tau_a``), index-matched like the dermis under it. A numpy Monte Carlo traces photons through it with no
absorption, records where each one leaves and its path length L, and the absorbing slab's answers are then the means
of exp(-tau_a L) over the photons leaving each way (absorption only weights paths). Four answers per (tau_a, tau_s):

``rc``  light straight in, back out of the top (the epidermis's own glow)
``tc``  light straight in, out of the bottom into the dermis
``rd``  light diffuse (cosine-weighted) from the dermis, back down into it
``td``  light diffuse from the dermis, out of the top
``tcd`` the part of ``tc`` that crossed without scattering (still straight down)

and the dermis under it, a half-space with isotropic reduced scattering and single-scattering albedo a, over
``one_minus_a``: ``dermis_c`` its reflectance for light straight in, ``dermis_d`` for diffuse light (the epidermis
scatters most of what it passes, so the dermis sees it diffuse; the classical dipole is for light straight in only).

The skin's reflectance is then rc + ((tc - tcd) dermis_d + tcd dermis_c) td / (1 - rd dermis_d)
(skin_optics.reflectance); the renderer walks the epidermis with the slab's numbers and the dermis itself
(film.slang). Deterministic: run it again and the file does not change.

    python experimental/orrun-render/tools/skin_epidermis_table.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTS = (
    ROOT / "experimental/orrun-render/src/orrunrender/data/skin_epidermis.npz",
    ROOT / "packages/splatchar/src/splatchar/data/skin_epidermis.npz",
)
TAU_S = np.concatenate([[0.0], np.geomspace(1e-3, 20.0, 47)])  # reduced scattering optical thickness
TAU_A = np.concatenate([[0.0], np.geomspace(1e-4, 40.0, 63)])  # absorption optical thickness
ONE_MINUS_A = np.concatenate([[0.0], np.geomspace(1e-5, 1.0, 71)])  # dermis: 1 - single-scattering albedo
N = 200_000
MAX_COLLISIONS = 200_000


def _paths(tau_s: float, diffuse: bool, rng) -> tuple[np.ndarray, np.ndarray]:
    """Photons into a non-absorbing slab z in [0, 1] (entering at z = 0 going +z): exit side (True = back out of the
    side they came in) and path length, both (N,)."""
    if diffuse:
        mu = np.sqrt(rng.random(N))  # cosine-weighted
    else:
        mu = np.ones(N)
    if tau_s == 0.0:
        return np.zeros(N, bool), 1.0 / mu
    z, L = np.zeros(N), np.zeros(N)
    back, done = np.zeros(N, bool), np.zeros(N, bool)
    alive = np.arange(N)
    while len(alive):
        s = rng.exponential(1.0 / tau_s, len(alive))
        zn = z[alive] + s * mu[alive]
        out_b, out_f = zn < 0.0, zn > 1.0
        step = np.where(out_b, -z[alive] / np.where(mu[alive] == 0, 1e-30, mu[alive]),
                        np.where(out_f, (1.0 - z[alive]) / np.where(mu[alive] == 0, 1e-30, mu[alive]), s))
        L[alive] += np.abs(step)
        ex = out_b | out_f
        back[alive[out_b]] = True
        done[alive[ex]] = True
        stay = alive[~ex]
        z[stay] = zn[~ex]
        mu[stay] = rng.random(len(stay)) * 2.0 - 1.0  # isotropic
        alive = stay
    return back, L


def _half_space(diffuse: bool, rng, n: int = N) -> np.ndarray:
    """Collisions before each photon leaves a non-absorbing half-space (z > 0, entering at z = 0); -1 for photons
    still inside after MAX_COLLISIONS, counted as never leaving (about 0.2% of them; at the smallest tabled 1 - a,
    1e-5, their weight a^n is under e^-2, so the reflectance loses under 0.0003)."""
    mu = np.sqrt(rng.random(n)) if diffuse else np.ones(n)
    z = np.zeros(n)
    out = np.full(n, -1, np.int64)
    alive = np.arange(n)
    for c in range(MAX_COLLISIONS):
        if not len(alive):
            break
        zn = z[alive] + rng.exponential(1.0, len(alive)) * mu[alive]
        ex = zn < 0.0
        out[alive[ex]] = c
        stay = alive[~ex]
        z[stay] = zn[~ex]
        mu[stay] = rng.random(len(stay)) * 2.0 - 1.0
        alive = stay
    return out


def build() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261217)
    out = {k: np.zeros((len(TAU_A), len(TAU_S))) for k in ("rc", "tc", "rd", "td")}
    for j, ts in enumerate(TAU_S):
        for diffuse, (kr, kt) in ((False, ("rc", "tc")), (True, ("rd", "td"))):
            back, L = _paths(ts, diffuse, rng)
            att = np.exp(-np.outer(TAU_A, L))  # (a, N)
            out[kr][:, j] = (att * back).mean(1)
            out[kt][:, j] = (att * ~back).mean(1)
            if not diffuse:
                out.setdefault("tcd", np.zeros_like(out["tc"]))[:, j] = np.exp(-(TAU_A + ts))
    a = 1.0 - ONE_MINUS_A
    derm = {}
    for diffuse, k in ((False, "dermis_c"), (True, "dermis_d")):
        n = _half_space(diffuse, rng)
        ok = n >= 0
        # weight a^(collisions) per photon that left (a = 1: every photon leaves)
        derm[k] = np.array([(np.where(ok, ai ** np.maximum(n, 0), 0.0)).mean() for ai in a])
    return {"tau_a": TAU_A, "tau_s": TAU_S, "one_minus_a": ONE_MINUS_A,
            **{k: v.astype(np.float32) for k, v in {**out, **derm}.items()}}


if __name__ == "__main__":
    t = build()
    for p in OUTS:
        np.savez_compressed(p, **t)
        print("wrote", p)
