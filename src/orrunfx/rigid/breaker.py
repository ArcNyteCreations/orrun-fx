# SPDX-License-Identifier: GPL-3.0-or-later
"""Pieces that break again where something hits them hard enough (Breakable.breaks; docs/DESTRUCTION.md).

The solver runs its substeps in batches. When a contact pressed a piece harder than it bears (rigid_crush.slang), the
batch is taken back to the start of that substep, the piece is cut round the hit (destruction/cuts.py), its parts take
over its motion, its glue and its place, and the substep is taken again: so what hit it meets the parts, not a whole
piece that has already taken the blow. The parts are glued with the material's own strength and break apart as any
other pieces do.

What is built (shapes, bonds) follows from the list of cuts alone, so a checkpoint keeps that list."""

from __future__ import annotations

import struct
from dataclasses import replace
from typing import Any

import numpy as np

from ..destruction import cuts as C
from ..destruction.bonds import KIND_GLUE, Bond, solver_stiffness
from ..destruction.build import spot_strength, spots_of
from ..destruction.rebar import GROUP as REBAR
from ..simkit.prims import Kernels, buffer
from .bonds import BondTable
from .core import BATCH, GONE, MAX_HITS, Part
from .hull import Hull, convex_hull

POINT = 0.9  # a lump of size d cracks under a point load of strength * d^2 / POINT (point load test, Broch and Franklin 1972)
PART = 0.1  # m/s: parts that start inside a neighbour (cracks are rough) ease out of it, and are not thrown
SMALLEST = 0.22  # parts are not cut below this share of the first pieces' size,
LEAST = 0.008  # nor below this size [m]
RINGS = 6.0  # a blow lasts about this many crossings of the piece by a sound wave
MOST_PARTS = 8
BONDS_PER_BODY = 6  # room
WIDTH = C.COLUMNS + 1  # numbers per cut in the log: the cut and the step it was made in
SAVED = ("x lo q v force vprev slept quiet held island wake pair_at col blam broken broke_step load bforce peak counters pair "
         "events clock").split()  # fmt: skip


def _turn(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def weaker(b: Bond, f: float) -> Bond:
    """A blow is over sooner than a step, and glue only feels the step's average of it. The glue of a piece that the
    blow cracked gives as if it had felt the peak."""
    return replace(b, tension=b.tension * f, compression=b.compression * f, shear=b.shear * f, torque=b.torque * f)


def room_of(br, pieces: int) -> int:
    """Bodies a breakable may add."""
    return max(int(br.max_pieces) - pieces, 0) if br.max_pieces else 3 * pieces


class Breaker:
    """Owns the pieces that came later. ``solids``: per breakable of the solver, (Breakable, BuiltBreakable);
    ``changed`` is called when bodies or bonds were added or taken back."""

    def __init__(self, core, solids: list, skip: list, max_dt: float, changed=lambda: None):
        self.core, self.solids, self.changed, self.max_dt = core, solids, changed, float(max_dt)
        self.spots = [spots_of(br) for br, _ in solids]
        self.k = Kernels.get(core.rp, "rigid_crush.slang", ("rb_crush",))
        self.copy = Kernels.get(core.rp, "words_copy.slang", ("words_copy",))["words_copy"]
        core.part = PART
        core.touch()
        self.tree = C.Tree([br for br, _ in solids], solids[0][1].first_body)
        self.made, self.bonds0 = core.made, len(core.bonds) if core.bonds is not None else 0
        self._bodies0, self._skip0 = list(core.bodies), list(skip)
        self._bonds_first = list(core.bonds.bonds) if core.bonds is not None else []
        self._built = np.array(core.data0)
        self._k0 = core.bonds.stiffness.copy() if core.bonds is not None else np.zeros(0)
        self.size = [max((bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3), 1e-6) for _, bb in solids]
        self.room = [room_of(br, len(bb.fracture.pieces)) for br, bb in solids]
        self.cuts: list[C.Cut] = []
        self.steps: list[int] = []  # the step each was made in
        self.lost = 0  # hits that found no room
        self._saves: dict = {}
        self._run = 2
        self._start()

    # -- what is built -----------------------------------------------------------------------------------------------
    def _start(self) -> None:
        core = self.core
        self.cuts, self.steps = [], []
        core.bodies = list(self._bodies0)
        self.pieces: dict[int, Any] = dict(self.tree.piece)
        self.owner = dict(self.tree.owner)
        self.level = {b: 0 for b in self.pieces}
        self.parent: dict[int, int] = {}
        self.dead: set[int] = set()
        self.used = [0] * len(self.solids)
        self.keep: set[int] = set()  # bodies that would not come apart: left whole
        self._flags: tuple | None = None  # (broken, broke_step) as they were at the cuts being built
        self.skip = list(self._skip0)
        self.bond_list: list[Bond] = list(self._bonds_first)
        self.stiffness = self._k0.copy()
        self._bonds_of: dict[int, list[int]] = {}
        for i, b in enumerate(self.bond_list):
            for e in (b.a, b.b):
                if e >= 0:
                    self._bonds_of.setdefault(e, []).append(i)

    def log(self) -> np.ndarray:
        return np.array([[*c.row(), s] for c, s in zip(self.cuts, self.steps, strict=True)], np.float64).reshape(-1, WIDTH)

    def follow(self, log: np.ndarray, keep=(), broken=None, broke_step=None) -> None:
        """Build what the solver had after these cuts, with the bodies ``keep`` left whole (the state itself is the
        checkpoint's; ``broken`` and ``broke_step`` are its, by bond)."""
        kept = {int(b) for b in keep}
        log = np.asarray(log, np.float64).reshape(-1, WIDTH)
        self._flags = (broken, broke_step)
        if np.array_equal(log, self.log()):
            self.keep = kept
            self.arm()
            return
        self._start()
        self.keep = kept
        self._built = np.zeros((0, 36), np.float32)
        self._flags = (broken, broke_step)
        for c, s in zip(C.from_array(log[:, : C.COLUMNS]), log[:, -1], strict=True):
            self._build(c, int(s))
        self._upload()

    def crush(self) -> np.ndarray:
        """Per body: the push it breaks again under [N], 0 where none does, and a step over a blow's length in it."""
        out = np.zeros((self.core.nb, 2), np.float32)
        out[:, 1] = 1.0
        for b, p in self.pieces.items():
            if b in self.dead or b in self.keep:
                continue
            k = self.owner[b]
            br, bb = self.solids[k]
            hull = np.ptp(p.hull_vertices, axis=0)
            d = min(float(p.volume) ** (1 / 3), 2.0 * float(hull.min()))
            if self.level[b] >= br.breaks or self.used[k] + 2 > self.room[k]:
                continue
            if float(p.volume) ** (1 / 3) < max(SMALLEST * self.size[k], LEAST):
                continue
            m = bb.material
            blow = RINGS * d / np.sqrt(m.youngs / m.density)
            out[b] = m.tensile * br.strength * self._spot(k, p.centre) * d * d / POINT, max(1.0, self.max_dt / blow)
        return out

    def _spot(self, k: int, place) -> float:
        """What weak and strong spots (``Breakable.spots``) make of the strength there."""
        return spot_strength(self.spots[k], place) if self.spots[k] else 1.0

    def arm(self) -> None:
        self.core.write("crush", self.crush())

    def _upload(self, kept: np.ndarray | None = None) -> None:
        """``kept``: the bonds' rows as they are now, to carry on from."""
        core = self.core
        new = [core.set_shapes(), core.set_skip(self.skip)]
        if self.bond_list:
            n = len(core.bodies)
            x = np.array([p.position for p in core.bodies], float)  # (in doubles, as the first ones were built)
            t = BondTable(self.bond_list, x, np.array([p.rotation for p in core.bodies], float), self.stiffness)
            core.bonds = t
            data, lam = t.rows(core.mass[:n], core.inertia[:n])
            built, self._built = self._built, data.copy()
            if core.yields and kept is not None:  # what has given stays given
                m = min(len(built), len(kept))
                data[:m, 3:6] += kept[:m, 3:6] - built[:m, 3:6]
                data[:m, 6:10], data[:m, 26] = kept[:m, 6:10], kept[:m, 26]
                data[:m, 19:23] *= kept[:m, 19:23] / built[:m, 19:23]
            core.data0 = self._built
            core.lam0[:] = 0.0
            core.lam0[: len(t)] = lam
            new.append(core.set_bonds(data))
        if any(new):
            core.touch()
        else:
            core._write_info()
        self.arm()
        self.changed()

    def _build(self, c: C.Cut, step: int) -> list[tuple[int, int, float]]:
        """Bodies and bonds of one cut. Returns (new bond, the bond it is a share of, its share) of the shares."""
        core, k = self.core, c.breakable
        br, bb = self.solids[k]
        parent, whole = core.bodies[c.body], self.pieces[c.body]
        fr = self.tree.make(c, whole)
        parts = fr.pieces
        hulls: list[Hull] = [convex_hull(p.hull_vertices) for p in parts]
        weight = parent.density * parent.hull.volume / sum(h.volume for h in hulls)
        assert c.first == len(core.bodies)
        for i, (p, h) in enumerate(zip(parts, hulls, strict=True)):
            core.bodies.append(Part(h, np.asarray(p.centre, float) + h.com, density=weight, friction=parent.friction,
                                    bounce=parent.bounce, damping=parent.damping,
                                    velocity=parent.velocity))
            b = c.first + i
            self.pieces[b], self.owner[b], self.level[b], self.parent[b] = p, k, self.level[c.body] + 1, c.body
        self.dead.add(c.body)
        self.used[k] += len(parts)
        shares = []
        broke = self._broke_step
        m = bb.material
        near = lambda x: int(np.argmin([np.linalg.norm(p.centre - x) for p in parts]))  # noqa: E731
        size = float(whole.volume) ** (1 / 3)
        for i in self._bonds_of.pop(c.body, []):
            b = self.bond_list[i]
            side = "a" if b.a == c.body else "b"
            out = np.asarray(b.normal, float) * (1.0 if side == "a" else -1.0)
            if b.kind == KIND_GLUE and not b.group.startswith(REBAR):
                b = weaker(b, c.glue)
            if b.kind != KIND_GLUE or b.area <= 0 or (0 <= broke(i) < step):  # a joint, or a crack already
                got = [(near(np.asarray(b.point)), 1.0, np.asarray(b.point, float))]
            else:
                area, cen = C.shares(parts, np.asarray(b.point, float), out, b.area, 0.12 * size)
                order = np.argsort(-area, kind="stable")
                got = [(int(j), float(area[j] / b.area), cen[j]) for j in order if area[j] > 0.02 * b.area]
                got = got[: max(1, 1 + self._bond_room())]
                whole_share = sum(g[1] for g in got)
                got = [(j, f / whole_share, x) for j, f, x in got]
            first = i
            for n, (j, f, x) in enumerate(got):
                mine = replace(b, **{side: c.first + j}, point=x, tension=b.tension * f, compression=b.compression * f,
                               shear=b.shear * f, torque=b.torque * f**1.5, lever=b.lever * f**0.5, material_stiffness=b.material_stiffness * f,
                               area=b.area * f)
                if n == 0:
                    self.bond_list[i], at = mine, i
                    self.stiffness[i] *= f
                else:
                    at = self._add_bond(mine, self.stiffness[i] / max(got[0][1], 1e-9) * f)
                    shares.append((at, i, f))
                self._bonds_of.setdefault(c.first + j, []).append(at)
            if len(got):
                shares.append((i, i, got[0][1]))
            # parts that touch the neighbour without holding it start in it by its roughness: apart while the glue holds
            other = b.b if side == "a" else b.a
            if other >= 0 and b.kind == KIND_GLUE and not b.group.startswith(REBAR):
                self.skip = [s for s in self.skip if s[2] != i]
                self.skip += [(c.first + j, other, first) for j in range(len(parts))]
        self.skip += [(c.first + j, (y if x == c.body else x), -1) for x, y, b in self.skip if b < 0 and c.body in (x, y)
                      for j in range(len(parts))]
        first = len(self.bond_list)
        inner = []
        for fc in fr.facets if br.glue else ():
            if self._bond_room() <= 0:
                break
            a, s = fc.area, br.strength * c.glue * self._spot(k, fc.centre)
            length = size / len(parts) ** (1 / 3)
            bond = Bond(c.first + fc.a, c.first + fc.b, fc.centre, fc.normal, tension=m.tensile * a * s, compression=m.compressive * a * s,
                        shear=m.shear * a * s, torque=m.tensile * a**1.5 / 6.0 * s, kind=KIND_GLUE, group=br.name,
                        material_stiffness=m.youngs * a / length, area=a, give=br.bend * length,
                        lever=0.5 * a**0.5, softens=True)
            at = self._add_bond(bond, 0.0)
            inner.append(bond)
            for e in (bond.a, bond.b):
                self._bonds_of.setdefault(e, []).append(at)
            self.skip.append((bond.a, bond.b, at))
        if inner:
            w = np.array([1.0 / (p.density * p.hull.volume) for p in core.bodies])
            self.stiffness[first:] = solver_stiffness(inner, w, self.max_dt)
        self.cuts.append(c)
        self.steps.append(step)
        return shares

    def _bond_room(self) -> int:
        return self.core.nbond - len(self.bond_list)

    def _add_bond(self, b: Bond, k: float) -> int:
        self.bond_list.append(b)
        self.stiffness = np.append(self.stiffness, k)
        return len(self.bond_list) - 1

    def _broke_step(self, i: int) -> int:
        if self._flags is None:
            self._flags = self.core.read("broken", np.int32), self.core.read("broke_step", np.int32)
        broken, at = self._flags
        return int(at[i]) if broken[i] and i < len(at) else -1

    # -- stepping ----------------------------------------------------------------------------------------------------
    def _pools(self):
        for pool in (self.core.debris, self.core.shards):
            if pool is not None:
                yield pool

    def _copy(self, back: bool) -> None:
        """Keep the solver's state, or bring the kept one back."""
        core = self.core
        live = [core.b[n] for n in (*SAVED, *(("bdata",) if core.yields else ()))] + [p.b[n] for p in self._pools() for n in p.SAVED]
        key = tuple((int(b.device_address), int(b.size)) for b in live)
        kept = self._saves.get("key") == key
        if not kept:
            for r in self._saves.get("recs", ()):
                r.free()
            spare = [buffer(core.dev, b.size) for b in live]
            recs = []
            for pairs in (zip(live, spare, strict=True), zip(spare, live, strict=True)):
                rec = core.rp.record()
                for a, b in pairs:
                    n = a.size // 4
                    rec.dispatch(self.copy, n, struct.pack("<QQII", a.device_address, b.device_address, n, 0), barrier=False)
                rec.end()
                recs.append(rec)
            self._saves = {"key": key, "recs": recs, "spare": spare}
        self._saves["recs"][int(back)].submit()

    def step(self, h: float, steps: int) -> None:
        core = self.core
        if not self.crush_left():
            while steps > 0:
                n = min(steps, BATCH)
                core.run(h, n)
                steps -= n
            return
        while steps > 0:
            n = min(steps, self._run, BATCH)
            parity, start = core.parity, int(core.read("counters", np.int32)[1])
            self._copy(False)
            core.run(h, n)
            c = core.read("counters", np.int32)
            if c[6] == 0:
                steps -= n
                self._run = min(BATCH, 2 * self._run)
                continue
            hits = core.read("hits")[: 8 * min(int(c[6]), MAX_HITS)].reshape(-1, 8)
            before = int(c[7]) - 1 - start
            self._copy(True)
            core.parity = parity
            if before > 0:
                core.run(h, before)
            steps -= before
            self._cut(hits, start + before, h)
            self._run = 1

    def crush_left(self) -> bool:
        return any(br.breaks > 0 and self.used[k] + 2 <= self.room[k] for k, (br, _) in enumerate(self.solids))

    def _cut(self, hits: np.ndarray, step: int, h: float) -> None:
        core = self.core
        ids = hits[:, 0].copy().view(np.int32)
        limit = core.read("crush")[::2]
        done, shares = [], []
        self._flags = None
        had = len(self.bond_list)
        for b in np.unique(ids):
            mine = hits[ids == b]
            r = mine[np.lexsort((mine[:, 4], mine[:, 5], mine[:, 6], -mine[:, 2]))[0]]  # the hardest
            k = self.owner[int(b)]
            left = self.room[k] - self.used[k]
            parts = min(int(np.clip(2 + round(2.0 * float(r[2]) / float(limit[b])), 3, MOST_PARTS)), left)
            at = r[4:7].astype(float) + core.x0[b]
            c = C.Cut(k, int(b), len(core.bodies), parts, 0, (float(at[0]), float(at[1]), float(at[2])),
                      int(self.solids[k][0].seed) * 7919 + len(self.cuts) + 1, step * h, min(1.0, float(r[7])))
            fr = self.tree.make(c, self.pieces[int(b)]) if parts >= 2 else None
            if fr is None or not 2 <= len(fr.pieces) <= left:
                self.lost += 1
                self.keep.add(int(b))
                continue
            c = replace(c, count=len(fr.pieces))
            shares += self._build(c, step)
            done.append(c)
        if done:
            self._upload(core.read("bdata").reshape(-1, 36) if core.yields else None)
            self._take_over(done, shares, had)
        self.arm()

    def _take_over(self, done: list[C.Cut], shares: list, had: int) -> None:
        """The parts go on where the pieces were, with their motion: momentum as it was, energy never more."""
        core = self.core
        nb = core.nb
        x, lo, q = (core.read(n).reshape(-1, w).astype(np.float64) for n, w in (("x", 3), ("lo", 3), ("q", 4)))
        v, f = core.read("v").reshape(-1, 6).astype(np.float64), core.read("force").reshape(-1, 6)
        vprev, held = core.read("vprev").reshape(-1, 3), core.read("held", np.int32)
        island, quiet = core.read("island", np.int32), core.read("quiet")
        col = core.read("col", np.int32)
        moved = {}
        for c in done:
            p, kids = c.body, np.arange(c.first, c.first + c.count)
            m = core.mass[kids]
            r = np.array([_turn(q[p], core.x0[i].astype(float) - core.x0[p]) for i in kids])
            # hulls weigh a little differently from their whole, so their middle isn't quite its: they stay where they
            # are, and turn about their own middle, or they would drift
            mid = r - (m[:, None] * r).sum(0) / m.sum()
            w = v[p, 3:]
            own = lambda i: core.inertia[i]  # noqa: E731
            wl = _turn(q[p] * np.array([-1.0, -1.0, -1.0, 1.0]), w)
            was = float(wl @ own(p) @ wl)
            vr = np.cross(w, mid)
            now = float((m * (vr**2).sum(1)).sum() + sum(wl @ own(i) @ wl for i in kids))
            s = min(1.0, np.sqrt(was / now)) if now > 0 else 1.0
            x[kids], q[kids], lo[kids] = x[p] + r, q[p], lo[p]
            v[kids, :3], v[kids, 3:] = v[p, :3] + s * vr, s * w
            vprev[kids] = v[kids, :3]
            f[kids, :3], f[kids, 3:] = f[p, :3] * (m / m.sum())[:, None], f[p, 3:] * (m / m.sum())[:, None]
            held[kids], held[p] = 0, GONE
            island[kids], quiet[kids] = kids, 0.0
            island[p] = p
            v[p], f[p] = 0.0, 0.0
            for half in (0, nb):
                col[half + kids], col[half + p] = -1, -1
            moved[p] = (kids, x[kids].copy())
        for n, a, t in (("x", x, np.float32), ("lo", lo, np.float32), ("q", q, np.float32), ("v", v, np.float32), ("force", f, np.float32),
                        ("vprev", vprev, np.float32), ("held", held, np.int32), ("island", island, np.int32), ("quiet", quiet, np.float32),
                        ("col", col, np.int32)):  # fmt: skip
            core.write(n, a, t)
        if core.nbond:
            lam, broken = core.read("blam").reshape(-1, 8), core.read("broken", np.int32)
            lam[had:] = core.lam0[had:]
            for at, of, share in shares:  # (in order: a bond's own share comes after those it gave away)
                lam[at, :6] = lam[of, :6] * share
                lam[at, 6:] = core.lam0[at, 6:]
            broken[had: len(self.bond_list)] = 0
            core.write("blam", lam)
            core.write("broken", broken, np.int32)
        for pool in self._pools():
            if hasattr(pool, "rehost"):  # what waits in their cracks
                pool.rehost(moved, x, q)
