# SPDX-License-Identifier: GPL-3.0-or-later
"""Sleeping islands for the rigid solver (docs/SPARSE_SOLVERS.md).

A rigid body that has been still for ``quiet_time`` seconds falls asleep together with everything it
touches, is glued to or welded to (its island). A sleeping body is flagged kinematic in Newton, with zero
velocity: XPBD does not move it and gives it infinite mass in contacts, glue leaves bonds between two
sleepers alone, and Newton's broad phase drops every pair of two sleepers (or a sleeper and the ground),
so a settled pile costs almost nothing.

It wakes, with its whole island, when

* an awake body touches it (checked every substep, right after collision detection and before the solve,
  so the solve already treats it as a moving body), or
* the force coupled solvers put on it (fluid, cloth) changes by more than ``force_share`` of its weight.

Decisions to sleep are made once a frame on the host (``end_frame``), outside any recorded frame graph;
waking is device-only and runs inside the graph. While nothing sleeps every array the solver reads is
bit-identical to a run without sleeping (the effective inverse masses equal the model's).
"""

from __future__ import annotations

import numpy as np
import warp as wp
from newton import BodyFlags

KINEMATIC = int(BodyFlags.KINEMATIC)


@wp.kernel
def _wake_on_contact(
    count: wp.array[wp.int32],
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    asleep: wp.array[wp.int32],
    island: wp.array[wp.int32],
    wake: wp.array[wp.int32],
):
    c = wp.tid()
    if c >= count[0]:
        return
    s0 = shape0[c]
    s1 = shape1[c]
    if s0 < 0 or s1 < 0:
        return
    a = shape_body[s0]
    b = shape_body[s1]
    if a < 0 or b < 0:
        return  # the ground never wakes anything
    if asleep[a] != 0 and asleep[b] == 0:
        wake[island[a]] = 1
    if asleep[b] != 0 and asleep[a] == 0:
        wake[island[b]] = 1


@wp.kernel
def _wake_on_force(
    wrench: wp.array[wp.spatial_vector],
    slept_with: wp.array[wp.spatial_vector],
    weight: wp.array[float],
    share: float,
    asleep: wp.array[wp.int32],
    island: wp.array[wp.int32],
    wake: wp.array[wp.int32],
):
    i = wp.tid()
    if asleep[i] == 0:
        return
    d = wrench[i] - slept_with[i]
    if wp.length(wp.spatial_top(d)) > share * weight[i]:
        wake[island[i]] = 1


@wp.kernel
def _apply_wake(
    wake: wp.array[wp.int32],
    island: wp.array[wp.int32],
    asleep: wp.array[wp.int32],
    flags: wp.array[wp.int32],
    quiet: wp.array[float],
):
    i = wp.tid()
    if asleep[i] != 0 and wake[island[i]] != 0:
        asleep[i] = 0
        flags[i] = flags[i] & ~KINEMATIC
        quiet[i] = 0.0


@wp.kernel
def _clear(a: wp.array[wp.int32]):
    a[wp.tid()] = 0


def island_labels(solver, extra=()) -> np.ndarray:
    """Island of every body (connected components): bodies touching now, unbroken glue bonds, plus the
    ``extra`` (m, 2) body pairs given. Host side, once a frame."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    s = solver
    n = s.model.body_count
    pairs = [np.asarray(e, np.int64).reshape(-1, 2) for e in extra]
    c = s.contacts
    k = int(c.rigid_contact_count.numpy()[0])
    if k:
        sb = s.model.shape_body.numpy()
        s0, s1 = c.rigid_contact_shape0.numpy()[:k], c.rigid_contact_shape1.numpy()[:k]
        ok = (s0 >= 0) & (s1 >= 0)
        a, b = sb[s0[ok]], sb[s1[ok]]
        ok = (a >= 0) & (b >= 0)
        pairs.append(np.stack([a[ok], b[ok]], 1))
    if s.glue is not None:
        ga, gb = s.glue.body_a.numpy(), s.glue.body_b.numpy()
        ok = (ga >= 0) & (gb >= 0) & ~s.glue.broken_mask()
        pairs.append(np.stack([ga[ok], gb[ok]], 1))
    pairs.append(np.stack([np.arange(n), np.arange(n)], 1))
    e = np.concatenate(pairs).astype(np.int64)
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


class RigidSleep:
    """Island sleeping for one ``NewtonRigidSolver``; see the module notes."""

    def __init__(self, solver, linear: float = 0.02, angular: float = 0.1, quiet_time: float = 0.5,
                 force_share: float = 0.1):
        self.solver = solver
        self.linear = float(linear)  # m/s
        self.angular = float(angular)  # rad/s
        self.quiet_time = float(quiet_time)  # s
        self.force_share = float(force_share)  # of the body's weight
        m = solver.model
        n = m.body_count
        d = solver.device
        self.n = n
        self.asleep = wp.zeros(n, dtype=wp.int32, device=d)
        self.island = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=d)
        self.wake = wp.zeros(n, dtype=wp.int32, device=d)
        self.quiet = wp.zeros(n, dtype=float, device=d)
        self.slept_with = wp.zeros(n, dtype=wp.spatial_vector, device=d)
        g = float(np.linalg.norm(np.asarray(solver._gravity, float))) or 9.81
        self.weight = wp.array((m.body_mass.numpy() * g).astype(np.float32), dtype=float, device=d)
        self._shape_body = m.shape_body
        # bodies held together for good: every joint between two bodies (welds); free joints hang on the world
        jp, jc = m.joint_parent.numpy(), m.joint_child.numpy()
        keep = (jp >= 0) & (jc >= 0)
        self._joint_pairs = np.stack([jp[keep], jc[keep]], 1).astype(np.int64) if keep.any() else np.zeros((0, 2), np.int64)
        self._last_x = None
        self._was_asleep = np.zeros(n, bool)
        self.frames_asleep = 0  # body-frames spent asleep (stats)
        self.wakes = 0  # bodies woken (stats)

    def reset(self) -> None:
        for a in (self.asleep, self.wake):
            a.zero_()
        self.quiet.zero_()
        self.island.assign(np.arange(self.n, dtype=np.int32))
        f = self.solver.model.body_flags.numpy()
        self.solver.model.body_flags.assign(f & ~KINEMATIC)
        self.solver.solver._refresh_kinematic_state()
        self._last_x = None
        self._was_asleep = np.zeros(self.n, bool)
        self.frames_asleep = 0
        self.wakes = 0

    # -- every substep (device only, graph-safe) ----------------------------------------------------
    def wake_up(self, contacts, wrench) -> None:
        """Wake every sleeping island an awake body touches or a changed force pushes. Call after collide."""
        s = self.solver
        d = s.device
        wp.launch(_wake_on_contact, contacts.rigid_contact_max,
                  [contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                   self._shape_body, self.asleep, self.island, self.wake], device=d)
        wp.launch(_wake_on_force, self.n, [wrench, self.slept_with, self.weight, self.force_share, self.asleep,
                                           self.island, self.wake], device=d)
        wp.launch(_apply_wake, self.n, [self.wake, self.island, self.asleep, s.model.body_flags, self.quiet], device=d)
        wp.launch(_clear, self.n, [self.wake], device=d)
        s.solver._refresh_kinematic_state()

    # -- once a frame (host) -------------------------------------------------------------------------
    def end_frame(self, frame_dt: float) -> None:
        s = self.solver
        n = self.n
        if not n:
            return
        q = s.state_0.body_q.numpy()
        qd = s.state_0.body_qd.numpy()
        asleep = self.asleep.numpy().astype(bool)
        quiet = self.quiet.numpy()
        island = self.island.numpy()
        self.frames_asleep += int(asleep.sum())
        self.wakes += int((self._was_asleep & ~asleep).sum())
        x = q[:, :3].astype(np.float64)
        lin = np.linalg.norm(qd[:, :3], axis=1)
        ang = np.linalg.norm(qd[:, 3:], axis=1)
        still = (lin < self.linear) & (ang < self.angular)
        if self._last_x is not None:
            still &= np.linalg.norm(x - self._last_x, axis=1) < self.linear * frame_dt
        self._last_x = x
        quiet = np.where(asleep, quiet, np.where(still, quiet + frame_dt, 0.0))
        frozen = s.frozen_mask()  # held off screen (core/activity.py): not still, just not stepped
        quiet[frozen] = 0.0
        # islands: touching bodies, unbroken bonds, joints, and what already sleeps together
        label = island_labels(s, [self._joint_pairs, np.stack([np.arange(n), island], 1)])
        ready = quiet >= self.quiet_time
        ready_island = np.ones(label.max() + 1, bool)
        np.logical_and.at(ready_island, label, ready | asleep)
        any_awake = np.zeros(label.max() + 1, bool)
        np.logical_or.at(any_awake, label, ~asleep)
        sleep_now = ready_island[label] & any_awake[label] & ~frozen
        # one representative per island: its lowest body index
        rep = np.full(label.max() + 1, n, np.int64)
        np.minimum.at(rep, label, np.arange(n))
        new_island = np.where(asleep | sleep_now, rep[label], np.arange(n)).astype(np.int32)
        self.quiet.assign(quiet.astype(np.float32))
        self._was_asleep = asleep | sleep_now
        if not sleep_now.any():
            if not np.array_equal(new_island, island):
                self.island.assign(new_island)
            return
        flags = s.model.body_flags.numpy()
        flags[sleep_now] |= KINEMATIC
        s.model.body_flags.assign(flags)
        qd[sleep_now] = 0.0
        s.state_0.body_qd.assign(qd)
        sw = self.slept_with.numpy()
        sw[sleep_now] = s._wrench.numpy()[sleep_now]
        self.slept_with.assign(sw)
        asleep |= sleep_now
        self.asleep.assign(asleep.astype(np.int32))
        self.island.assign(new_island)
        s.solver._refresh_kinematic_state()

    def stats(self) -> dict:
        asleep = int(self.asleep.numpy().sum())
        return {"asleep": asleep, "awake": self.n - asleep, "body_frames_asleep": self.frames_asleep, "woken": self.wakes}
