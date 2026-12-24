# SPDX-License-Identifier: GPL-3.0-or-later
"""Sleeping islands for the Slang rigid solver: the rules of solvers/rigid_sleep.py (docs/SPARSE_SOLVERS.md).

The host decides once a frame which islands fall asleep; waking (an awake body touches one, or the force on one
changes) runs on the GPU inside the step."""

from __future__ import annotations

import numpy as np

ASLEEP = 1
STILL = 4 | 8  # held: not there, or waiting for its cue (rigid/core.py)


def island_labels(solver, extra=()) -> np.ndarray:
    """Island of every body: bodies touching now, unbroken bonds, and the ``extra`` (m, 2) body pairs given."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = solver.core.nb
    pairs = [np.asarray(e, np.int64).reshape(-1, 2) for e in extra]
    c = solver.core.contacts()
    ok = (c["b"] >= 0) & (c["gap"] < 1e-3)
    pairs.append(np.stack([c["a"][ok], c["b"][ok]], 1))
    if solver.glue is not None:
        a, b = solver.glue.body_a, solver.glue.body_b
        ok = (a >= 0) & (b >= 0) & ~solver.glue.broken_mask()
        pairs.append(np.stack([a[ok], b[ok]], 1))
    still = (solver.core.read("held", np.int32)[:n] & STILL) != 0
    if still.any():  # what is held in place joins nothing, as a fixed shape does not
        pairs = [p[~still[p].any(1)] for p in pairs]
    pairs.append(np.stack([np.arange(n), np.arange(n)], 1))
    e = np.concatenate(pairs).astype(np.int64)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]


class _Array:
    """One of the solver's per-body arrays, read back on demand."""

    def __init__(self, solver, name: str, dtype, mask: int | None = None):
        self._get = lambda: solver.core.read(name, dtype)[: solver.core.nb]
        self._mask = mask

    def numpy(self) -> np.ndarray:
        a = self._get()
        return (a & self._mask).astype(np.int32) if self._mask is not None else a


class SlangRigidSleep:
    def __init__(self, solver, linear: float = 0.02, angular: float = 0.1, quiet_time: float = 0.5):
        self.solver = solver
        self.linear, self.angular, self.quiet_time = float(linear), float(angular), float(quiet_time)
        self.n = solver.core.nb
        self.asleep = _Array(solver, "held", np.int32, ASLEEP)
        self.island = _Array(solver, "island", np.int32)
        self._last_x = np.zeros((0, 3))  # (an array from the start: a checkpoint of the first frame has it)
        self._was_asleep = np.zeros(self.n, bool)
        self.frames_asleep = 0
        self.wakes = 0

    def reset(self) -> None:
        self._last_x = np.zeros((0, 3))  # (an array from the start: a checkpoint of the first frame has it)
        self._was_asleep = np.zeros(self.n, bool)
        self.frames_asleep = self.wakes = 0

    def end_frame(self, frame_dt: float) -> bool:
        """Put still islands to sleep. True when every body was asleep through the frame already."""
        s, n, core = self.solver, self.n, self.solver.core
        if not n:
            return False
        held = core.read("held", np.int32)[:n]
        asleep = (held & ASLEEP) != 0
        v = core.read("v")[: 6 * n].reshape(n, 6)
        x = core.read("x")[: 3 * n].reshape(n, 3).astype(np.float64)
        quiet, island = core.read("quiet")[:n], core.read("island", np.int32)[:n]
        self.frames_asleep += int(asleep.sum())
        self.wakes += int((self._was_asleep & ~asleep).sum())
        still = (np.linalg.norm(v[:, :3], axis=1) < self.linear) & (np.linalg.norm(v[:, 3:], axis=1) < self.angular)
        if len(self._last_x):
            still &= np.linalg.norm(x - self._last_x, axis=1) < self.linear * frame_dt
        self._last_x = x
        quiet = np.where(asleep, quiet, np.where(still, quiet + frame_dt, 0.0))
        put = (held & STILL) != 0
        frozen = s.frozen_mask() | put  # held off screen (core/activity.py): not still, just not stepped
        quiet[frozen] = 0.0
        label = island_labels(s, [np.stack([np.arange(n), island], 1)])
        k = int(label.max()) + 1
        ready, awake = np.ones(k, bool), np.zeros(k, bool)
        np.logical_and.at(ready, label, (quiet >= self.quiet_time) | asleep)
        np.logical_or.at(awake, label, ~asleep)
        now = ready[label] & awake[label] & ~frozen
        first = np.full(k, n, np.int64)  # an island is named by its lowest body
        np.minimum.at(first, label, np.arange(n))
        new = np.where(asleep | now, first[label], np.arange(n)).astype(np.int32)
        core.write("quiet", quiet)
        if not np.array_equal(new, island):
            core.write("island", new, np.int32)
        self._was_asleep = asleep | now
        if not now.any():
            due = np.isfinite(core.cue_body) if core.cues is not None else np.zeros(n, bool)
            return bool((asleep | (put & ~(due & ((held & 8) != 0)))).all())
        core.write("held", np.where(now, held | ASLEEP, held), np.int32)
        v[now] = 0.0
        core.write("v", v)
        slept = core.read("slept")[: 6 * n].reshape(n, 6)
        slept[now] = core.read("force")[: 6 * n].reshape(n, 6)[now]
        core.write("slept", slept)
        return False

    def stats(self) -> dict:
        asleep = int(self.asleep.numpy().sum())
        there = self.n - int(((self.solver.core.read("held", np.int32)[: self.n] & STILL) != 0).sum())
        return {"asleep": asleep, "awake": there - asleep, "body_frames_asleep": self.frames_asleep, "woken": self.wakes}
