# SPDX-License-Identifier: GPL-3.0-or-later
"""Singeing (docs/HAIR.md, H7d): fibres in hot gas heat up, and keratin past about 200 C shrivels and chars.

Read only on the gas side, like the wind (kernels: ``hair_wind`` and ``hair_heat`` in hair_gas.slang): the gas solver's ``temperature`` channel (kelvin above
ambient, cell centred) is sampled at every fibre point through its own trilinear sampler.

Each point is a thin keratin cylinder heated by forced convection (lumped: a 80 um hair is one temperature
through its section, Biot ~ 1e-3):

    dT/dt = (T_gas - T) / tau,   tau = rho c d / (4 h),   h = Nu k_air / d

with Nu for a cylinder in cross flow (Hilpert's correlation, floored at the still-air value), so a hair caught
in a flame reaches the flame's temperature in about a tenth of a second and cools as fast once it leaves.

Damage is a rate: nothing below ``SINGE_ON`` (keratin starts to denature and bubble near 200 C), a full char in
``CHAR_TIME`` seconds at ``CHAR_FULL`` (about 350 C, where hair burns) and above. A charred stretch shrinks
(singed hair shrivels to a fraction of its length), crinkles, darkens, and stays that way after it cools.
"""

from __future__ import annotations

import numpy as np

KERATIN_C = 1500.0  # J/(kg K), dry hair
SINGE_ON = 180.0  # K above ambient (about 200 C)
CHAR_FULL = 330.0  # K above ambient (about 350 C)
CHAR_TIME = 0.25  # s to char fully at CHAR_FULL and above
SHRINK = 0.6  # a fully charred stretch keeps 40 % of its length
CRINKLE = 0.9  # rad: the kink a fully charred point takes
CHAR_RGB = (0.035, 0.028, 0.022)  # linear, charred keratin


class Heat:
    """Per point fibre temperature and char of one ``FibreSolver``."""

    def __init__(self, solver, density: np.ndarray):
        n = solver.S * solver.n
        self.T = solver._zeros(n, 1)
        self.char = solver._zeros(n, 1)
        self._rho_c = solver._arr(np.broadcast_to(np.asarray(density, np.float64)[:, None] * KERATIN_C,
                                                  (solver.S, solver.n)).ravel(), 1)
        self._applied = np.zeros((solver.S, solver.n))  # char the rest shape was last shrivelled to
        self._base = np.array(solver._rest_P, np.float64)  # the unburnt rest shape

    def chars(self, S: int, n: int) -> np.ndarray:
        return self.char.numpy().reshape(S, n).astype(np.float64)

    def shrivel(self, solver, every: float = 0.02) -> bool:
        """Remake the rest shape where the char grew by ``every`` or more since the last time: charred segments
        shorten and kink (each point its own fixed direction), the rest of the fibre is unchanged."""
        c = self.chars(solver.S, solver.n)
        if not (c - self._applied > every).any():
            return False
        self._applied = c
        P0 = self._base
        seg = np.diff(P0, axis=1)
        L0 = np.linalg.norm(seg, axis=2)
        t = seg / np.maximum(L0, 1e-30)[..., None]
        cs = 0.5 * (c[:, 1:] + c[:, :-1])  # char per segment
        L = L0 * (1.0 - SHRINK * cs)
        # kink: turn each segment about a per-point axis square to it by CRINKLE * char (fixed pseudo-random)
        rng = np.random.default_rng(12345)
        a = rng.normal(size=t.shape)
        a -= np.einsum("snd,snd->sn", a, t)[..., None] * t
        a /= np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-12)
        ang = CRINKLE * cs * np.where(np.arange(t.shape[1]) % 2 == 0, 1.0, -1.0)[None]
        t2 = t * np.cos(ang)[..., None] + np.cross(a, t) * np.sin(ang)[..., None]
        t2[:, :1] = t[:, :1]  # the clamped root segment keeps the follicle's angle
        P = np.concatenate([P0[:, :1], P0[:, :1] + np.cumsum(t2 * L[..., None], axis=1)], axis=1)
        solver.set_rest(P)
        rl = np.zeros((solver.S, solver.n))
        rl[:, :-1] = L
        solver.rest_len.assign(rl.ravel().astype(np.float32))
        return True


def charred_colour(rgb: np.ndarray, char: np.ndarray) -> np.ndarray:
    """Colours (..., 3) darkened toward charred keratin by ``char`` (..., 0..1)."""
    c = np.clip(char, 0.0, 1.0)[..., None]
    return rgb * (1.0 - c) + np.asarray(CHAR_RGB) * c
