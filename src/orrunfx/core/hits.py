# SPDX-License-Identifier: GPL-3.0-or-later
"""Where and when things of a shot hit each other (docs/DESTRUCTION.md "Effects where things hit").

The shot is played on a private copy. Every thing's surface is covered with points, and each point's way from one frame to the
next is followed against the other thing's surface, both ways round, in four smaller steps so that a swung blade's way is
curved. So nothing is missed however fast it goes, and it works the same for things moved by keys (a sword through a shield)
and for simulated ones. A simulated thing bounces off within a frame, before its points get through: for those the way they
were going at the frame's start is followed too, and counts where they then lost that speed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

STEPS = 4  # smaller steps a frame, along the arc
SAMPLES = 700  # points on each thing
MOST = 400  # hits kept: the hardest
MOST_THINGS = 4000


@dataclass(frozen=True)
class Hit:
    frame: float
    at: tuple[float, ...]
    normal: tuple[float, ...]  # out of ``b`` where it was hit
    way: tuple[float, ...]  # m/s, how ``a`` moved past ``b`` there
    speed: float  # m/s straight into the surface
    a: str
    b: str


class Thing:
    """A closed or open surface over the frames: its own points, and a matrix or all points per frame."""

    def __init__(self, name: str, v, f, poses=None, points=None, simulated=False, start=None):
        self.name, self.owner = name, name.split("/")[0]
        self.v, self.f = np.asarray(v, float), np.asarray(f, np.int64).reshape(-1, 3)
        self.poses: Any = None if poses is None else np.asarray(poses, float)  # (frames, 4, 4)
        self.points: Any = None if points is None else np.asarray(points, np.float32)  # (frames, n, 3)
        self.simulated, self.start = simulated, start  # start: m/s it sets off with
        tri = self.v[self.f]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        rng = np.random.default_rng(len(self.v) * 7919 + len(self.f))
        n = min(len(self.v), SAMPLES // 2)
        corner = rng.permutation(len(self.v))[:n]
        t = rng.choice(len(self.f), SAMPLES - n, p=area / area.sum())
        u, w = np.sqrt(rng.random((len(t), 1))), rng.random((len(t), 1))
        self.pick = np.concatenate([np.repeat(corner[:, None], 3, 1), self.f[t]])
        self.share = np.concatenate([np.tile([1.0, 0.0, 0.0], (n, 1)), np.concatenate([1 - u, u * (1 - w), u * w], 1)])
        self.size = float(np.linalg.norm(np.ptp(self.v, axis=0)))
        self._mesh = None

    def moves(self) -> bool:
        q = self.poses if self.poses is not None else self.points
        return bool(self.simulated or np.abs(q - q[:1]).max() > 1e-6)

    def matrix(self, t: float) -> np.ndarray:
        """Its place at a frame (between two frames along the turn)."""
        a = int(np.clip(np.floor(t), 0, len(self.poses) - 1))
        b, k = min(a + 1, len(self.poses) - 1), t - a
        if k < 1e-9 or a == b:
            return self.poses[a]
        from scipy.spatial.transform import Rotation

        A, B = self.poses[a], self.poses[b]
        turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
        out = np.eye(4)
        out[:3, :3] = A[:3, :3] @ Rotation.from_rotvec(k * turn).as_matrix()
        out[:3, 3] = (1 - k) * A[:3, 3] + k * B[:3, 3]
        return out

    def _all(self, t: float) -> np.ndarray:
        a = int(np.clip(np.floor(t), 0, len(self.points) - 1))
        b, k = min(a + 1, len(self.points) - 1), t - a
        return (1 - k) * self.points[a].astype(float) + k * self.points[b].astype(float)

    def samples(self, t: float) -> np.ndarray:
        if self.poses is not None:
            m = self.matrix(t)
            return np.einsum("ij,ijk->ik", self.share, self.v[self.pick]) @ m[:3, :3].T + m[:3, 3]
        return np.einsum("ij,ijk->ik", self.share, self._all(t)[self.pick])

    def carry(self, t0: float, t1: float) -> np.ndarray:
        """How the whole of it goes from one time to another (of a body that bends: the best fit)."""
        if self.poses is not None:
            return self.matrix(t1) @ np.linalg.inv(self.matrix(t0))
        a, b = self._all(t0), self._all(t1)
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
        out = np.eye(4)
        out[:3, :3] = vt.T @ d @ u.T
        out[:3, 3] = cb - out[:3, :3] @ ca
        return out

    def ways(self, t: float, p: np.ndarray, q: np.ndarray, over: float) -> tuple[np.ndarray, np.ndarray]:
        """Where ways from ``p`` to ``q`` (world, against this thing as it stands at ``t``), ``over`` metres longer, first go
        in: the share of the way (inf: nowhere) and the normal out there."""
        import warp as wp

        m = self.matrix(t) if self.poses is not None else np.eye(4)
        v = self.v if self.poses is not None else self._all(t)
        if self._mesh is None:
            self._mesh = wp.Mesh(wp.array(v, dtype=wp.vec3, device="cpu"), wp.array(self.f.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))
        elif self.poses is None:
            self._mesh.points.assign(v.astype(np.float32))
            self._mesh.refit()
        a, d = (p - m[:3, 3]) @ m[:3, :3], (q - p) @ m[:3, :3]
        far = np.linalg.norm(d, axis=1)
        d = d / np.maximum(far, 1e-12)[:, None]
        back = 1e-4 * max(self.size, 1e-3)  # what stands right on the surface still counts
        hit, normal = wp.zeros(len(a), dtype=wp.float32, device="cpu"), wp.zeros(len(a), dtype=wp.vec3, device="cpu")
        wp.launch(_first(), dim=len(a), device="cpu", inputs=[
            self._mesh.id, wp.array(a - back * d, dtype=wp.vec3, device="cpu"), wp.array(d, dtype=wp.vec3, device="cpu"),
            wp.array(far + over + back, dtype=wp.float32, device="cpu")], outputs=[hit, normal])
        h = hit.numpy().astype(float)
        on = (h >= 0) & (far > 1e-9)
        return np.where(on, np.clip((h - back) / np.maximum(far, 1e-12), 0.0, 1.0), np.inf), normal.numpy().astype(float) @ m[:3, :3].T


_KERNEL = None


def _first():
    global _KERNEL
    if _KERNEL is None:
        import warp as wp

        @wp.kernel(module="unique")
        def first_way_in(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), far: wp.array(dtype=wp.float32),
                         hit: wp.array(dtype=wp.float32), normal: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            hit[i] = -1.0
            q = wp.mesh_query_ray(mesh, o[i], d[i], far[i])
            if q.result and wp.dot(q.normal, d[i]) < 0.0:  # ty: ignore[missing-attribute]
                hit[i] = q.t  # ty: ignore[missing-attribute]
                normal[i] = q.normal  # ty: ignore[missing-attribute]

        _KERNEL = first_way_in
    return _KERNEL


def _move(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    return p @ m[:3, :3].T + m[:3, 3]


def _pair(a: Thing, b: Thing, t0: float, t1: float, fps: float, over: float, guess: tuple[np.ndarray, np.ndarray] | None = None):
    """The first touch of two things between two times: (time, place, normal out of b, a's speed past b), or None.
    ``guess``: how each would go on by itself, in place of what it did."""
    best = None
    for x, y, sign in ((a, b, 1.0), (b, a, -1.0)):
        p0 = x.samples(t0)
        # on: where a point at p0 that goes along with y ends up
        if guess is None:
            p1, on = x.samples(t1), _move(p0, y.carry(t0, t1))
            start, end, t = on, p1, t1
        else:  # against y as it stands at the start
            gx, gy = guess if sign > 0 else guess[::-1]
            p1, on = _move(p0, gx), _move(p0, gy)
            start, end, t = p0, _move(p1, np.linalg.inv(gy)), t0
        reach = np.linalg.norm(end - start, axis=1).max()
        if reach < 1e-9:
            continue
        k, n = y.ways(t, start, end, over)
        i = int(np.argmin(k))
        if not np.isfinite(k[i]):
            continue
        way = (p1[i] - on[i]) / (t1 - t0) * fps
        if best is None or k[i] < best[0]:
            best = (k[i], (1 - k[i]) * p0[i] + k[i] * p1[i], sign * n[i], sign * way)
    return None if best is None else (t0 + best[0] * (t1 - t0), *best[1:])


def _after(a: Thing, b: Thing, f: int, at: np.ndarray, fps: float) -> np.ndarray:
    """a's speed past b at a place, over the frame after ``f``."""
    return (_move(at[None], a.carry(f, f + 1))[0] - _move(at[None], b.carry(f, f + 1))[0]) * fps


def _on_its_own(x: Thing, f: int, fps: float) -> np.ndarray:
    """How it would go on from frame ``f`` if nothing stopped it."""
    if not x.simulated:
        return x.carry(f, f + 1)
    if f > 0:
        return x.carry(f - 1, f)
    m = np.eye(4)
    if x.start is not None:
        m[:3, 3] = np.asarray(x.start, float) / fps
    return m


def find(things: list[Thing], fps: float, of: str = "", against: str = "", least: float = 1.0, again: float = 0.15) -> list[Hit]:
    """Every hit between things at ``least`` m/s or faster, straight into the surface. ``of`` / ``against``: only hits of this
    thing, on that one ("" is any). Two things that keep touching hit once; they can hit again after ``again`` seconds apart."""
    if not things:
        return []
    F = len(things[0].poses if things[0].poses is not None else things[0].points)
    known = {t.owner for t in things}
    for name in (of, against):
        if name and name not in known:
            raise ValueError(f"nothing called {name!r} moves or stands in this shot; there is {', '.join(sorted(known)[:12])}")
    fits = lambda t, name: not name or t.owner == name  # noqa: E731
    pairs = []
    for i, a in enumerate(things):
        for b in things[i + 1:]:
            if a.owner == b.owner or not (a.moves() or b.moves()):
                continue
            if fits(a, of) and fits(b, against) or fits(b, of) and fits(a, against):
                # the one asked for is the one that strikes, else the one that moves
                turn = not (fits(a, of) and fits(b, against)) or (not of and not a.moves())
                pairs.append((b, a) if turn else (a, b))
    where = {id(t): np.stack([np.stack([(q := t.samples(f)).min(0), q.max(0)]) for f in range(F)]) for t in {id(t): t for p in pairs for t in p}.values()}
    last: dict[tuple[int, int], tuple[float, float]] = {}
    found: list[tuple[Hit, float]] = []
    for f in range(F - 1):
        for a, b in pairs:
            over = min(max(0.004, 0.005 * min(a.size, b.size)), 0.05)
            sa, sb = where[id(a)][f:f + 2], where[id(b)][f:f + 2]
            # room for turning within the frame, and for going on as before
            room = over + max(float(np.abs(s[1] - s[0]).max()) for s in (sa, sb))
            for x in (a, b):
                if x.simulated:
                    room = max(room, over + float(np.abs(_move(where[id(x)][f], _on_its_own(x, f, fps)) - where[id(x)][f]).max()))
            if np.any(sa[:, 0].min(0) > sb[:, 1].max(0) + room) or np.any(sb[:, 0].min(0) > sa[:, 1].max(0) + room):
                continue
            got = None
            for s in range(STEPS):
                got = _pair(a, b, f + s / STEPS, f + (s + 1) / STEPS, fps, 0.0)
                if got is not None:
                    break
            if a.simulated or b.simulated:
                g = _pair(a, b, f, f + 1, fps, over, (_on_its_own(a, f, fps), _on_its_own(b, f, fps)))
                if g is not None and (got is None or g[0] <= got[0] or -g[3] @ g[2] > -got[3] @ got[2]):
                    if -(_after(a, b, f, g[1], fps) @ g[2]) < 0.6 * -(g[3] @ g[2]):
                        got = g
            if got is None:
                continue
            t, at, n, way = got
            speed = float(-(way @ n))
            before = last.get((id(a), id(b)))
            last[(id(a), id(b))] = (t, max(speed, 0.0))
            if speed < least or (before is not None and t - before[0] < again * fps and speed < 2.0 * before[1]):
                continue
            found.append((Hit(float(t), tuple(map(float, at)), tuple(map(float, n)), tuple(map(float, way)), speed, a.owner, b.owner), min(a.size, b.size)))
    # many pieces of one thing that land at one place at once are one hit: the hardest
    kept: list[tuple[Hit, float]] = []
    for h, size in sorted(found, key=lambda q: -q[0].speed):
        if not any({h.a, h.b} == {k.a, k.b} and abs(h.frame - k.frame) <= 1.0 and np.linalg.norm(np.subtract(h.at, k.at)) < 0.5 * min(size, s) for k, s in kept):
            kept.append((h, size))
        if len(kept) >= MOST:
            break
    return sorted((h for h, _ in kept), key=lambda h: (h.frame, h.a, h.b))


def play(scene, frames: int, nodes: tuple[str, ...] = ()) -> list[Thing]:
    """Play a private copy of the scene from its start and write down where everything solid is: boxes, breakables' pieces,
    characters, the ground, and the graph ``nodes`` named (a mesh or a field model, as it is moved and carried)."""
    from ..camera.motion import Motion
    from ..core.simulation import Simulation
    from ..destruction.build import floor_height
    from ..destruction.fracture import box_mesh
    from ..destruction.sound import bake
    from ..destruction.cuts import cuts_of
    from ..solvers.animated import sample
    from .attach import Places, for_sim, quat_matrix, rigid
    from .character_view import triangulate_faces

    scene = for_sim(type(scene).from_dict(scene.to_dict()))  # what hangs on something gets its path
    fps = float(scene.settings.fps)
    r: Any = None
    person: Any = None
    people: dict[str, list] = {c.name: [] for c in scene.characters}
    bodies, cuts = [], []
    motion = Motion(scene)
    if any(b.solver == "rigid" for b in (*scene.rigid_boxes, *scene.breakables)) or people:
        sim: Any = Simulation(scene)
        r, person = sim.solvers.get("rigid"), sim.solvers.get("character")
        for f in range(frames + 1):
            if f:
                sim.step()
            if r is not None:
                bodies.append(np.asarray(r.body_transforms(), float).copy())
                cuts.append(cuts_of(r))
                motion.note(scene, _Frame(f, bodies[-1]))
            for name in people:
                people[name].append(np.asarray(person.skin_mesh(name)[0], np.float32).copy())
    out: list[Thing] = []
    still = np.repeat(np.eye(4)[None], frames + 1, 0)
    if bodies and bodies[0].size:
        speeds = {b.name: b.velocity for b in (*scene.rigid_boxes, *scene.breakables)}
        for o in bake(scene, bodies, fps, floor=False, cuts=cuts).objects:
            out.append(Thing(o.name, o.vertices, o.faces, o.matrices, simulated=True, start=speeds.get(o.name.split("/")[0])))
        if len(out) > MOST_THINGS:
            raise ValueError(f"{len(out):,} pieces are more than {MOST_THINGS:,}; use fewer pieces to look for hits")
    for b in scene.animated_boxes:
        v, tri = box_mesh(b.half_extents)
        out.append(Thing(b.name, v, tri, [rigid(p, quat_matrix(q)) for p, q in (sample(b, f / fps) for f in range(frames + 1))]))
    for name, pts in people.items():
        faces = person.skin_faces(name) if person is not None else None
        if faces is not None and pts:
            out.append(Thing(name, pts[0], triangulate_faces(*faces), points=np.stack(pts)))
    names = {t.owner for t in out}
    for k in nodes:
        if k and k not in names and k != "ground":
            out.append(_shape(scene, k, frames, fps, motion, Places))
    if out:
        ends = np.concatenate([t.samples(f) for t in out for f in {0, frames // 2, frames}])
        z, lo, hi = floor_height(scene), ends.min(0), ends.max(0)
        v, tri = box_mesh((*(0.5 * (hi - lo)[:2] + 5.0), 0.5))
        out.append(Thing("ground", v + [*(0.5 * (lo + hi))[:2], z - 0.5], tri, still))
    return out


@dataclass
class _Frame:
    frame: int
    bodies: np.ndarray


def _shape(scene, node: str, frames: int, fps: float, motion, Places) -> Thing:
    """A graph node's mesh or field model over the frames, carried along by what it hangs on."""
    from ..fields.model import FieldModel
    from . import nodegraph as G
    from . import scene_objects as SO

    data = scene.graph
    if node not in data["nodes"]:
        raise ValueError(f"nothing called {node!r} in the scene")
    g = G.Graph(data)
    moving = g.time_dependent(node)
    key = SO.of_node(data, node) or node

    def mesh(f):
        made = g.evaluate(node, {}, float(f), fps)
        got = next((v for v in made.values() if isinstance(v, FieldModel) or hasattr(v, "P") and v.count("prim")), None)
        if got is None:
            raise ValueError(f"{node!r} makes no mesh or field model to hit with")
        if isinstance(got, FieldModel):
            from .field_nodes import field_geometry

            got = field_geometry(got, 96, who=node)
        return np.asarray(got.P, float), np.asarray(got.triangles()[0], np.int64)

    v, tri = mesh(0)
    carried = np.stack([Places(data, scene, f, motion).carried(key) for f in range(frames + 1)])
    if not moving:
        return Thing(node, v, tri, carried)
    pts = []
    for f in range(frames + 1):
        p, t = mesh(f) if f else (v, tri)
        if len(p) != len(v) or len(t) != len(tri):
            raise ValueError(f"{node!r} changes its mesh from frame to frame, so its points can't be followed; move it instead")
        pts.append(_move(p, carried[f]))
    return Thing(node, pts[0], tri, points=np.stack(pts))


def to_text(hits: list[Hit]) -> str:
    r = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
    return json.dumps([{**asdict(h), "frame": round(h.frame, 4), "at": r(h.at), "normal": r(h.normal), "way": r(h.way), "speed": round(h.speed, 4)}
                       for h in hits], separators=(",", ":"))


def parse(text: str) -> list[Hit]:
    """Hits kept on a node. Raises ValueError with the reason."""
    if not text:
        return []
    try:
        out = [Hit(float(d["frame"]), *(tuple(float(c) for c in d[k]) for k in ("at", "normal", "way")), float(d["speed"]), str(d.get("a", "")), str(d.get("b", "")))
               for d in json.loads(text)]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"hits is a list like [{{\"frame\": 12, \"at\": [x, y, z], \"normal\": [0, 0, 1], \"way\": [vx, vy, vz], \"speed\": 4}}]: {e}") from None
    if any(len(v) != 3 for h in out for v in (h.at, h.normal, h.way)) or not np.isfinite([[h.frame, h.speed, *h.at, *h.normal, *h.way] for h in out]).all():
        raise ValueError("hits: at, normal and way are [x, y, z], all numbers finite")
    return out
