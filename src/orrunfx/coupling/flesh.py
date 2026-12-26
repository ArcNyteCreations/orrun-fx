# SPDX-License-Identifier: GPL-3.0-or-later
"""A character's flesh as a partner for tight cloth (``coupling.body.Flesh``): its skin goes out as a ``BodySurface``,
what the cloth pressed on it comes back as a load on the fat and skin.

The flesh solver (the character core) holds each skin point on springs given as frequencies, with no mass of its own. A load
needs one: a point's mass is chosen so that a steady pressure ``p`` sinks the skin by ``p * fat / FAT_MODULUS``,
what a fat layer of that thickness pressed over a wide area does. The spring's frequency (how the skin jiggles) stays as
it was. Along the skin the same mass meets the solver's slide springs, so friction drags the skin with it.

The skin feels at most ``PRESSURE_CAP`` along its normal; what a garment presses beyond that is left out and
counted (``capped``, ``lost``). Below the cap the skin gets exactly the force the cloth gave.
"""

from __future__ import annotations

import numpy as np

from .body import PRESSURE_CAP, BodyContact, BodySurface, vertex_areas_normals

FAT_MODULUS = 10e3  # Pa: fat under wide pressure (nearly incompressible, E 0.6-1 kPa and nu 0.49 give 10-17 kPa)


class SkinFlesh:
    """``Flesh`` over one character of the character solver. ``pose(frame)`` aims the rig at a frame (called at the
    start of each frame); ``mesh(t)`` gives the skin's vertices and triangles in world metres, ``t`` of the way
    (0 to 1) from the last frame's rig to the one aimed at."""

    def __init__(self, name: str, solver, mesh, pose, fps: float, carry=None):
        """``carry``: (V, K) skin particles and (V, K) weights moving each mesh vertex (sheet skins), None when the
        vertices are the particles."""
        self.name, self.solver, self.mesh, self.pose, self.fps = name, solver, mesh, pose, float(fps)
        self.carry = carry
        self.substeps = max(1, int(solver.settings.substeps))
        x, self.triangles = mesh(1.0)
        self.x = np.asarray(x, np.float64)
        self.v = np.zeros_like(self.x)
        self.frame = 0  # whole frames done
        self.sub = 0  # and substeps of the next one
        self.aimed = 0  # the frame the rig is aimed at
        area = vertex_areas_normals(self.x, self.triangles)[0]
        omega2 = 1.0 / np.maximum(solver.alpha_n.numpy().astype(np.float64), 1e-30)
        st = solver.settings
        self.fat = st.ref_thickness * (2.0 * np.pi * st.normal_hz) ** 2 / omega2  # m, as the solver's build took it
        self.mass = np.maximum(self._to_particles(area[:, None])[:, 0], 1e-12) * FAT_MODULUS / (self.fat * omega2)
        self.free = solver.inv_mass.numpy() > 0
        self.clear()

    def clear(self) -> None:
        self.accel = np.zeros((self.solver._P, 3))  # m/s^2 on the skin particles until the next contact
        self.pending = np.zeros((len(self.x), 3))  # N s pressed on each vertex since the last substep
        self.pending_dt = 0.0
        self.capped = 0
        self.lost = 0.0  # N the cap left out at the last contact
        self.force = np.zeros(3)  # N on the whole skin over the last substep
        self.impulse = np.zeros(3)  # N s the skin has been given in all

    def _to_particles(self, per_vertex: np.ndarray) -> np.ndarray:
        if self.carry is None:
            return per_vertex
        near, w = self.carry
        out = np.zeros((self.solver._P, per_vertex.shape[1]))
        for k in range(near.shape[1]):
            np.add.at(out, near[:, k], per_vertex * w[:, k : k + 1])
        return out

    @property
    def h(self) -> float:
        return 1.0 / (self.fps * self.substeps)

    @property
    def time(self) -> float:
        return (self.frame + self.sub / self.substeps) / self.fps

    # -- coupling.body.Flesh ---------------------------------------------------------------------------------------
    def body_surface(self, ahead: float = 0.0) -> BodySurface:
        """The skin now, or ``ahead`` seconds further along its own velocity (the cloth hands over more often than
        the flesh steps)."""
        return BodySurface(self.name, self.x + self.v * ahead, self.v, self.triangles)

    def apply_contact(self, contact: BodyContact) -> None:
        """More of what the cloth pressed; the next substep takes the mean over all of it."""
        self.pending = self.pending + np.asarray(contact.f, np.float64) * contact.dt
        self.pending_dt += contact.dt

    def _take_load(self) -> None:
        f = self.pending / self.pending_dt
        area, nrm = vertex_areas_normals(self.x, self.triangles)
        press = -(f * nrm).sum(1)
        over = np.maximum(press - PRESSURE_CAP * area, 0.0)
        f += nrm * over[:, None]
        self.capped, self.lost = int((over > 0).sum()), float(over.sum())
        self.force = f.sum(0)
        self.impulse = self.impulse + self.force * self.pending_dt
        self.accel = self._to_particles(f) / self.mass[:, None]
        self.pending, self.pending_dt = np.zeros_like(self.pending), 0.0

    def step(self, dt: float | None = None) -> None:
        """One flesh substep under what was pressed since the last one (or, with nothing new, what it felt then). ``dt`` is the flesh's own substep (``h``) or None."""
        if dt is not None and abs(dt - self.h) > 1e-6 * self.h:
            raise ValueError(f"the flesh steps at {1 / self.h:.0f} Hz, not {1 / dt:.0f}")
        s = self.solver
        if self.sub == 0:
            if self.aimed != self.frame + 1:  # not after a restore to this frame's start: aimed already
                self.pose(self.frame + 1)
                self.aimed = self.frame + 1
            s.substeps = self.substeps
        if self.pending_dt > 0:
            self._take_load()
        if self.accel.any():
            v = s.v.numpy()
            v[self.free] += (self.accel[self.free] * self.h).astype(np.float32)
            s.v.assign(v)
        s.step(self.h)
        self.sub += 1
        old, self.x = self.x, np.asarray(self.mesh(self.sub / self.substeps)[0], np.float64)
        self.v = (self.x - old) / self.h
        if self.sub == self.substeps:
            self.sub, self.frame = 0, self.frame + 1

    def snapshot(self):
        s = self.solver
        return (s.x.numpy().copy(), s.v.numpy().copy(), self.x.copy(), self.v.copy(), self.accel.copy(), self.impulse.copy(),
                self.pending, self.pending_dt, self.frame, self.sub, s.frame, s._sub)

    def restore(self, snap) -> None:
        """Back to a snapshot taken no more than one substep ago (the rig's aim stays where it is)."""
        s = self.solver
        x, v, sx, sv, acc, imp, self.pending, self.pending_dt, self.frame, self.sub, s.frame, s._sub = snap
        s.x.assign(x)
        s.v.assign(v)
        self.x, self.v, self.impulse = sx.copy(), sv.copy(), imp.copy()
        self.accel = acc.copy()
