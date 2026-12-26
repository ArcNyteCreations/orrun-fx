# SPDX-License-Identifier: GPL-3.0-or-later
"""What a body's limits may do to a pose (docs/plans/control-rig.md, step 1).

:class:`JointLimits` knows how far each joint goes. What happens at a limit is the character's own setting:

- ``warn`` (the default): a pose is kept as it was set. The controls turn amber and red, nothing moves. Where the rig picks the
  angles itself (dragging a hand, fitting a motion), joint ranges, ligaments and bones still stop it, so an elbow does not
  fold backwards; the estimated reach of the muscles only colours. A pose already past a limit may stay as far past it as it is.
- ``stop``: every pose is brought inside every limit.
- ``off``: nothing stops and nothing colours.

:func:`reader` gives the limits as such a character reads them; everything that asks ``allowed`` or ``project`` of a pose works on
any of the three. A solver that looks for angles starts with ``lim, q = lim.steer(q)``."""

from __future__ import annotations

import copy

import numpy as np

from .limits import JointLimits

MODES = ("warn", "stop", "off")
FREE = 180.0  # degrees either way: the range of a joint without limits
_OWN = ("_vmemo", "_memo_lock", "_readers", "_cols_of")  # what a view keeps for itself


class _View(JointLimits):
    """The same body as ``base``, read another way."""

    def __init__(self, base: JointLimits):
        base._names(), base._spans(), base._joint_columns()  # built once, shared from here on
        self.__dict__.update({k: v for k, v in base.__dict__.items() if k not in _OWN})
        self.base = base

    def columns_of(self, joints) -> np.ndarray:
        return self.base.columns_of(joints)

    def allowed(self, pose) -> np.ndarray | bool:
        Q, single = self._Q(pose)
        return True if single else np.ones(len(Q), bool)

    def project(self, pose, grid: int = 17, rounds: int = 2):
        return pose


class Free(_View):
    """``warn`` and ``off``: a pose is what it was set to."""

    def __init__(self, base: JointLimits, mode: str):
        super().__init__(base)
        self.mode = mode
        if mode == "off":
            self.range_lo, self.range_hi = np.minimum(base.range_lo, -FREE), np.maximum(base.range_hi, FREE)

    def values(self, pose, cols=None) -> np.ndarray:
        v = self.base.values(pose, cols)
        return np.zeros_like(v) if self.mode == "off" else v

    def steer(self, pose):
        return Steered(self, pose), pose


class Steered(_View):
    """For a solver that starts from ``pose``: a limit counts from where that pose already is, and muscles don't stop it."""

    def __init__(self, free: Free, pose):
        super().__init__(free.base)
        self.mode = free.mode
        Q, _ = self._Q(pose)
        self.range_lo, self.range_hi = np.minimum(free.range_lo, Q.min(0)), np.maximum(free.range_hi, Q.max(0))
        if free.mode == "off":
            return
        v = np.atleast_2d(free.base.values(Q if len(Q) > 1 else Q[0])).max(0)
        self.share = 1.0 / np.maximum(v, 1.0)
        n = len(self.lig.names)
        self.share[n : n + len(self.mus.names)] = 0.0

    def values(self, pose, cols=None) -> np.ndarray:
        v = self.base.values(pose, cols)
        if self.mode == "off":
            return np.zeros_like(v)
        return v * (self.share if cols is None else self.share[np.asarray(cols, np.int64)])

    allowed = JointLimits.allowed
    project = JointLimits.project

    def steer(self, pose):
        return super().steer(pose)


def locked(lim: JointLimits, pose, ks) -> JointLimits:
    """``lim`` for a solver that may not turn the degrees of freedom ``ks``: they stay as they are in ``pose``."""
    if not len(ks):
        return lim
    out = copy.copy(lim)
    ks, q = np.asarray(ks, np.int64), np.asarray(pose, float).reshape(-1)
    out.range_lo, out.range_hi = np.array(lim.range_lo, float), np.array(lim.range_hi, float)
    out.range_lo[ks] = out.range_hi[ks] = q[ks]
    return out


def reader(lim: JointLimits, mode: str = "warn") -> JointLimits:
    """``lim`` as a character whose ``limits`` are ``mode`` reads it (kept on ``lim``)."""
    if mode not in MODES:
        raise ValueError(f"limits must be one of {MODES}, got {mode!r}")
    if mode == "stop":
        return lim
    kept = lim.__dict__.setdefault("_readers", {})
    out = kept.get(mode)
    if out is None:
        out = kept[mode] = Free(lim, mode)
    return out
