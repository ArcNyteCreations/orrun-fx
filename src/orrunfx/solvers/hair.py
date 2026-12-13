# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair solver adapter: a scene's HairObjects on the shared clock with the other solvers (docs/HAIR.md, H7b).

Each HairObject is one ``hair.solver.FibreSolver``. A gas solver coupled in with a "field" rule hands over its
moving air at every sync step; every fibre point samples it, and real air drag (thin hair follows a gust, a
quill barely moves) pulls the fibres along. The hair does not push the air back: a groom's drag on a gas
domain's voxels is far below what the gas resolves.

Like the gas, the hair is called on every handover but takes only the steps it asked for (``substeps`` per
frame), spread evenly through the frame, so it never changes the other solvers' handover rate.
"""

from __future__ import annotations

import math

import numpy as np

from ..scene.scene import HairObject, Scene


def _divisor_at_least(n: int, total: int) -> int:
    for d in range(max(1, n), total + 1):
        if total % d == 0:
            return d
    return total


VIEW_FUR = 60_000  # fur fibres the viewport shows per Hair Object (an even pick of all of them)


class HairSolver:
    offscreen_policies = ("catch_up",)  # besides freeze (core/activity.py)

    def __init__(self, name: str = "hair"):
        self.name = name
        self.substeps = 1  # handovers it is called on; Simulation matches the other solvers' count
        self.max_dt = None
        self.objects: list[HairObject] = []
        self.solvers: dict = {}
        self._field = None

    # -- build ---------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        from ..hair.contact import ContactParams
        from ..hair.solver import FibreParams, FibreSolver

        self.device = device
        self.fps = scene.settings.fps
        self.gravity = tuple(scene.settings.gravity)
        self.objects = [h for h in scene.hair if h.solver == self.name]
        self.solvers = {}
        from ..hair import cooked

        self._grooms = {}
        self._fur = {}  # name -> FurMaker (H8), bound on first use
        for h in self.objects:
            got = cooked.get(h.groom)
            if got is None:
                raise ValueError(f"hair {h.name!r} has no groom: cook the graph (its Hair Object node) first")
            self._grooms[h.name] = got
            hc = ContactParams(friction=h.hair_friction, volume=h.hair_volume, squash=h.hair_squash)
            p = FibreParams(gravity=self.gravity, wind=tuple(h.wind), drag=0.0, air=float(h.air),
                            damping=float(h.damping), hold=float(h.hold), youngs_scale=float(h.stiffness),
                            substeps=1, hair_contact=hc if hc.on else None)
            self.solvers[h.name] = FibreSolver(got[0], p, body=got[1], device=device)
        for h in self.objects:  # bind any fur now, not on the first viewport frame
            self.fur(h.name, shown=0)
        self._calls = 0
        self._acc = 0.0
        self._activity_reset()

    def want(self) -> int:
        """Steps per frame the hair asks for (its most demanding object)."""
        return max((h.substeps for h in self.objects), default=1)

    def _every(self, dt: float) -> int:
        """Calls between two hair steps: the most that still gives every object its substeps."""
        calls = max(1, round(1.0 / (self.fps * dt)))  # calls per frame at this call's length
        return max(1, calls // _divisor_at_least(self.want(), calls))

    # -- stepping --------------------------------------------------------------
    def step(self, dt: float) -> None:
        self._acc += dt
        self._calls += 1
        if self._calls % self._every(dt):
            return
        h, self._acc = self._acc, 0.0
        for name, s in self.solvers.items():
            if name in self.frozen:
                self.frozen_steps += 1
                if self._policy == "catch_up":
                    self._missed[name] = self._missed.get(name, 0.0) + h
                continue
            s.set_air_field(self._field)
            s.step(h)

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def _activity_reset(self) -> None:
        self.frozen: set[str] = set()  # objects dormant off screen: not stepped, state kept
        self._missed: dict[str, float] = {}  # seconds missed under policy catch_up
        self._policy = "freeze"
        self.frozen_steps = 0
        self.catch_up_steps = 0

    @property
    def missed(self) -> float:
        return max(self._missed.values(), default=0.0)

    def regions(self):
        """One region per hair object: its fibres' box and fastest point."""
        from ..core.activity import Regions

        if not self.solvers:
            return Regions.empty()
        lo, hi, sp = [], [], []
        for s in self.solvers.values():
            P = s.points().reshape(-1, 3)
            lo.append(P.min(0))
            hi.append(P.max(0))
            sp.append(float(np.linalg.norm(s.velocities().reshape(-1, 3), axis=1).max(initial=0.0)))
        return Regions(np.array(lo), np.array(hi), np.array(sp))

    def set_relevance(self, levels, policy: str = "freeze") -> bool:
        names = list(self.solvers)
        self.frozen = set() if levels is None else {n for n, lv in zip(names, levels, strict=True) if int(lv) == 0}
        self._policy = policy
        if policy != "catch_up":
            self._missed = {}
        return False  # never part of a frame graph (graph_safe is False)

    def catch_up(self, budget: float) -> float:
        """Objects relevant again after catch_up: up to ``budget`` seconds of their missed time, at the step
        their substeps ask for (between frames). Returns the most time still missed."""
        for name, t_missed in list(self._missed.items()):
            if name in self.frozen:
                continue
            t = min(t_missed, budget)
            steps = max(1, math.ceil(t * self.fps * self.want() - 1e-9))
            s = self.solvers[name]
            s.set_air_field(self._field)
            for _ in range(steps):
                s.step(t / steps)
            self.catch_up_steps += steps
            left = t_missed - t
            if left > 1e-12:
                self._missed[name] = left
            else:
                del self._missed[name]
        return self.missed

    def reset(self) -> None:
        for h in self.objects:
            s = self.solvers[h.name]
            fibres, body = self._grooms[h.name][:2]
            self.solvers[h.name] = type(s)(fibres, s.p, body=body, device=self.device)
            self.solvers[h.name].cloth = s.cloth
        self._calls = 0
        self._acc = 0.0
        self._activity_reset()

    # -- coupling ----------------------------------------------------------------
    def set_velocity_field(self, source: str, field) -> None:
        """Feel a gas solver's moving air (coupling rule mode "field")."""
        self._field = field

    def set_liquid_field(self, source: str, liquid) -> None:
        """Get wet in a particle liquid (coupling rule fluid -> hair, mode "field"): soak, float and be carried
        under water, come out heavy and clumped, dry in ``dry_time`` (hair/wet.py)."""
        for h in self.objects:
            s = self.solvers[h.name]
            s.dry_time = float(h.dry_time)
            s.set_liquid_field(liquid)

    def set_surface(self, source: str, surface) -> None:
        """A cloth solver's garments as one mesh (``surface()``: points, velocities, triangles, thickness): the
        fibres stay on their side of it and slide under it (coupling rule cloth -> hair, one_way or lagged)."""
        from ..hair.cloth_contact import ClothContact

        for s in self.solvers.values():
            if s.cloth is None:
                s.cloth = ClothContact(self.device)
            s.cloth.set_surface(*surface)

    def surface_forces(self, source: str) -> np.ndarray | None:
        """Two-way (rule cloth <-> hair, lagged): the mean force (N) the fibres pressed on each of the cloth's
        surface points since the last handover, summed over the hair objects, indexed like ``surface()``."""
        out = None
        for h in self.objects:
            s = self.solvers[h.name]
            f = s.cloth.forces() if s.cloth is not None else None
            if f is not None:
                f = f * float(h.represents)  # each guide pushes for the real hairs it stands for
                out = f if out is None else out + f
        return out

    def graph_safe(self) -> bool:
        return False  # steps on some handovers only (host-side counting)

    # -- read-out ------------------------------------------------------------------
    def points(self, name: str) -> np.ndarray:
        """Fibre points now, (fibres, points per fibre, 3)."""
        return self.solvers[name].points()

    def fur(self, name: str, shown: int | None = VIEW_FUR, cam=None, guides=None):
        """The Hair Object's film-density fur made from the guides now (H8), or None when it makes none. At
        most ``shown`` fibres (an even pick that widens to cover the same skin); None makes them all."""
        from ..hair.fur import FurMaker, bind_fur

        obj = next((h for h in self.objects if h.name == name), None)
        got = self._grooms.get(name)
        if obj is None or not int(getattr(obj, "fur", 0)) or got is None or len(got) < 3 or got[2] is None:
            return None
        if name not in self._fur:
            pts, tris = got[2]
            self._fur[name] = FurMaker(bind_fur(pts, tris, got[0], count=int(obj.fur)), tris)
        return self._fur[name].make(got[2][0], self.points(name) if guides is None else guides, cam,
                                    shown=None if cam is not None else shown)

    def segments(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The fibres now as line segments (pairs of points, float32) and a colour per segment (the groom's Cd,
        else mid brown), for the viewport. With fur on, the fur's fibres (coloured by their nearest guide)."""
        gp = self.points(name)
        G, n = gp.shape[:2]
        P = gp.astype(np.float32)
        cd = self._grooms[name][0].point_extra.get("Cd")
        fr = self.fur(name, guides=gp)
        near = None
        if fr is not None and len(fr):
            near = fr.nearest
            P = fr.points.astype(np.float32)
        seg = np.stack([P[:, :-1], P[:, 1:]], 2).reshape(-1, 3)
        if cd is not None and np.shape(cd)[1:] == (3,) and np.size(cd) == gp.size:
            c = np.asarray(cd, np.float32).reshape(G, n, 3)
            rgb = (c[near] if near is not None else c)[:, :-1].reshape(-1, 3)
        else:
            rgb = np.tile(np.float32([0.35, 0.22, 0.12]), (len(seg) // 2, 1))
        pick = near if near is not None else slice(None)
        wet = self.solvers[name].wet
        if wet is not None:  # wet hair looks darker (water fills the gaps between fibres)
            w = wet.wetness(G, n)[pick]
            rgb = (rgb * (1.0 - 0.45 * (0.5 * (w[:, 1:] + w[:, :-1])).reshape(-1, 1))).astype(np.float32)
        heat = self.solvers[name].heat
        if heat is not None:  # singed stretches darken toward char
            from ..hair.heat import charred_colour

            c = heat.chars(G, n)[pick]
            rgb = charred_colour(rgb, (0.5 * (c[:, 1:] + c[:, :-1])).reshape(-1)).astype(np.float32)
        return np.ascontiguousarray(seg), rgb

    def state_arrays(self) -> list:
        return [a for s in self.solvers.values() for a in (s.x, s.v)]

    @staticmethod
    def _wet_stats(s) -> dict:
        if s.wet is None:
            return {"wet_points": 0, "max_wetness": 0.0}
        w = s.wet.wet.numpy()
        return {"wet_points": int((w > 0.05).sum()), "max_wetness": float(w.max(initial=0.0))}

    @staticmethod
    def _heat_stats(s) -> dict:
        if s.heat is None:
            return {"singed_points": 0, "max_char": 0.0, "max_fibre_temperature": 0.0}
        c, T = s.heat.char.numpy(), s.heat.T.numpy()
        return {"singed_points": int((c > 0.05).sum()), "max_char": float(c.max(initial=0.0)),
                "max_fibre_temperature": float(T.max(initial=0.0))}

    def stats(self) -> dict:
        out = {}
        for name, s in self.solvers.items():
            P = s.points()
            tip = P[:, -1] - P[:, 0]
            out[name] = {"fibres": int(s.S), "points": int(s.S * s.n), "air": self._field is not None,
                         "cloth_pushes": s.cloth.hits if s.cloth is not None else 0,
                         **self._heat_stats(s), **self._wet_stats(s),
                         "tip_offset": np.round(tip.mean(0), 5).tolist(),
                         "max_speed": float(np.linalg.norm(s.velocities(), axis=2).max(initial=0.0))}
        return {"objects": out, "frozen": sorted(self.frozen), "frozen_steps": self.frozen_steps,
                "catch_up_steps": self.catch_up_steps}
