# SPDX-License-Identifier: GPL-3.0-or-later
"""Stones on a skin: where each lies and what shape it has (docs/plans/stone-hide.md).

One form for all of them, whether grown, copied from a picture or moved by hand: a middle on the rest skin, a frame (long
way, across, out of the skin), an outline as radii round the middle, a height and colours. Around its outline every stone has
a cell, up to halfway to its neighbours: nothing of a stone leaves its cell, so stones can't cut each other."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

SIDES = 32  # radii round a stone
ANGLES = np.arange(SIDES) * (2 * np.pi / SIDES)
AROUND = np.stack([np.cos(ANGLES), np.sin(ANGLES)], 1)
TIGHT = 0.42  # the most of a stone's radius its skin may fall away over it
LEAN = 1.0  # the most of its height a leaning stone gains on its high side
NEAR = 14  # neighbours looked at for a cell
REACH = 1.3  # a cell with no neighbour on a side ends at this times the stone's own size
STEPS = 50  # rounds of evening out
SETTLE = 16  # of them before sizes are looked at
CORNERS = 1.06  # a cell is this much more than its stone and gap: the stone's corners are round (measured)
PER_STONE = 60  # samples of the skin a stone, on average


@dataclass
class Stones:
    """``n`` stones on a rest skin, metres."""

    centre: np.ndarray  # (n, 3) on the skin
    frame: np.ndarray  # (n, 3, 3) rows: along, across, out of the skin
    outline: np.ndarray  # (n, SIDES)
    cell: np.ndarray  # (n, SIDES)
    height: np.ndarray  # (n,)
    bend: np.ndarray  # (n, 3) the skin under it: z = (a x x + 2 b x y + c y y) / 2
    colour: np.ndarray  # (n, 3, 3) linear: most of it, its bands, its thin lines
    seed: np.ndarray  # (n,)
    layer: np.ndarray  # (n,) which layer of the hide it belongs to
    lean: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (n, 2) how much higher it is a radius along and across; none: level
    crisp: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) times the hide's own fullness: more is a harder edge

    def __post_init__(self):
        if len(self.lean) != len(self.centre):
            self.lean = np.zeros((len(self.centre), 2))
        if len(self.crisp) != len(self.centre):
            self.crisp = np.ones(len(self.centre))

    def __len__(self) -> int:
        return len(self.centre)

    def take(self, which) -> Stones:
        return Stones(**{f.name: getattr(self, f.name)[which] for f in fields(self)})

    @property
    def area(self) -> np.ndarray:
        return area_of(self.outline)

    @property
    def tall(self) -> np.ndarray:
        """The most a stone may stand out."""
        return self.height * (1.4 + np.minimum(np.abs(self.lean).sum(1), LEAN))

    @property
    def deep(self) -> np.ndarray:
        """How far each goes under the skin: a part of its height, so that a bend doesn't lift its rim off."""
        return (0.6 * self.height + 0.0006) * np.where(self.crisp > 1, 2, 1)  # (a ridge spans more of a bend)

    @staticmethod
    def none() -> Stones:
        z = np.zeros
        return Stones(z((0, 3)), z((0, 3, 3)), z((0, SIDES)), z((0, SIDES)), z(0), z((0, 3)), z((0, 3, 3)), z(0, np.int64), z(0, np.int64))

    @staticmethod
    def joined(them: list[Stones]) -> Stones:
        them = [s for s in them if len(s)]
        if not them:
            return Stones.none()
        return Stones(**{f.name: np.concatenate([getattr(s, f.name) for s in them]) for f in fields(Stones)})


def area_of(radii: np.ndarray) -> np.ndarray:
    """The area inside radii at even angles."""
    return 0.5 * np.sin(2 * np.pi / radii.shape[-1]) * (radii * np.roll(radii, -1, -1)).sum(-1)


def under(them: Stones, p: np.ndarray) -> np.ndarray:
    """Which of the places ``p`` lie under one of ``them``."""
    out = np.zeros(len(p), bool)
    for k in range(len(them)):
        q = (p - them.centre[k]) @ them.frame[k].T
        r = radius_at(np.repeat(them.outline[k][None], len(q), 0), q[:, 0], q[:, 1])
        out |= (np.hypot(q[:, 0], q[:, 1]) < r) & (np.abs(q[:, 2]) < them.outline[k].max())
    return out


def clear_of(s: Stones, them: Stones) -> Stones:
    """The stones whose middles and most of whose rims don't lie on one of ``them``; what is left of a rim is drawn in."""
    if not len(s) or not len(them):
        return s
    out, keep = s.outline.copy(), np.ones(len(s), bool)
    for k in range(len(them)):
        wide = them.outline[k].max()

        def share(p, k=k):
            q = np.einsum("ij,...j->...i", them.frame[k], p - them.centre[k])
            x, y = q[..., 0], q[..., 1]
            return np.hypot(x, y) / radius_at(np.repeat(them.outline[k][None], x.size, 0), x.ravel(), y.ravel()).reshape(x.shape), np.abs(q[..., 2]) < wide  # noqa: B023

        mid, near = share(s.centre)
        keep &= ~((mid < 1.1) & near)
        for turn in range(10):  # only as far in as it must
            room, near_ = share(s.centre[:, None] + np.einsum("nji,nkj->nki", s.frame[:, :2], AROUND[None] * out[..., None]))
            on = (room < 1.06) & near_
            if turn == 0:
                keep &= on.mean(1) < 0.4
            if not on.any():
                break
            out = np.where(on, 0.9 * out, out)
    return Stones(**{**{f.name: getattr(s, f.name) for f in fields(s)}, "outline": out}).take(keep)


def shape_of(radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(length over width, the angle of the length) of outlines, from their second moments."""
    u = AROUND[None] * radii[..., None]
    w = radii**2  # a wedge's area, whose own middle lies at 2/3 of its radius
    mid = (w[..., None] * u * (2 / 3)).sum(1) / w.sum(1)[:, None]
    xx, yy, xy = (0.5 * (w * a * b).sum(1) / w.sum(1) for a, b in ((u[..., 0], u[..., 0]), (u[..., 1], u[..., 1]), (u[..., 0], u[..., 1])))
    xx, yy, xy = xx - mid[:, 0] ** 2, yy - mid[:, 1] ** 2, xy - mid[:, 0] * mid[:, 1]
    half = np.hypot(0.5 * (xx - yy), xy)
    m = 0.5 * (xx + yy)
    return np.sqrt((m + half) / np.maximum(m - half, 1e-30)), 0.5 * np.arctan2(2 * xy, xx - yy)


def turned(radii: np.ndarray, angle) -> np.ndarray:
    """Outlines turned by ``angle`` (n,) round their middles."""
    at = (ANGLES[None] - np.asarray(angle, float).reshape(-1, 1)) / (2 * np.pi) * SIDES
    i = np.floor(at).astype(int)
    t, rows = at - i, np.arange(len(radii))[:, None]
    return (1 - t) * radii[rows, i % SIDES] + t * radii[rows, (i + 1) % SIDES]


def radius_at(radii: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The outline's radius of row k of ``radii`` towards (x, y) of row k."""
    at = np.arctan2(y, x) / (2 * np.pi) * SIDES
    i = np.floor(at).astype(np.int64)
    t, row, all_ = at - i, np.arange(len(radii)) * SIDES, radii.ravel()
    # one over the radius runs smoothly along a straight side, so a cubic through four of them keeps sides straight
    a, b, c, d = (1.0 / np.maximum(all_.take(row + (i + k) % SIDES), 1e-9) for k in (-1, 0, 1, 2))
    out = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
    return 1.0 / np.clip(out, 0.8 * np.minimum(b, c), 1.4 * np.maximum(b, c))  # (it swings past beside a sharp corner)


@dataclass
class Skin:
    """The rest skin as points spread evenly over it, for growing on."""

    p: np.ndarray
    n: np.ndarray
    along: np.ndarray  # which way a stone's length lies
    size: np.ndarray  # times the pattern's own size, here
    layer: np.ndarray
    each: np.ndarray  # m2 of skin a point stands for


def spread(points: np.ndarray, tris: np.ndarray, each: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Even points over a mesh, one for every ``each`` m2: (points, smooth normals, triangle, weights in it)."""
    p = np.asarray(points, float)
    q = p[tris]
    fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    size = 0.5 * np.linalg.norm(fn, axis=1)
    vn = np.stack([np.bincount(tris.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    rng = np.random.default_rng(seed)
    upto = np.cumsum(size)
    n = max(int(upto[-1] / each), 1)
    t = np.searchsorted(upto, (np.arange(n) + rng.random(n)) * upto[-1] / n).clip(0, len(tris) - 1)
    r = rng.random((n, 2))
    s = np.sqrt(r[:, 0])
    w = np.stack([1 - s, s * (1 - r[:, 1]), s * r[:, 1]], 1)
    nn = np.einsum("nk,nkc->nc", w, vn[tris[t]])
    return np.einsum("nk,nkc->nc", w, q[t]), nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30), t, w


def _flat(v: np.ndarray, n: np.ndarray, spare=(0.0, 0.0, 1.0)) -> np.ndarray:
    """``v`` along the skin, as unit vectors; where it stands straight up from it, ``spare`` or x in its place."""
    bad = np.zeros(len(v), bool)
    for other in (np.zeros(3), np.asarray(spare, float), np.array([1.0, 0, 0])):
        got = np.where(bad[:, None], other, v)
        f = got - n * np.einsum("ij,ij->i", got, n)[:, None]
        size = np.linalg.norm(f, axis=1)
        bad = size < 1e-3 * np.maximum(np.linalg.norm(got, axis=1), 1e-30)
        v = got
        if not bad.any():
            break
    return f / np.maximum(size, 1e-30)[:, None]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def frames(n: np.ndarray, along: np.ndarray, turn: np.ndarray | float = 0.0) -> np.ndarray:
    x = _flat(along, n)
    y = np.cross(n, x)
    c, s = np.cos(turn), np.sin(turn)
    c, s = (np.broadcast_to(a, (len(n),))[:, None] for a in (c, s))
    return np.stack([c * x + s * y, c * y - s * x, n], 1)


def _metric(frame: np.ndarray, aspect: np.ndarray) -> np.ndarray:
    """(n, 3, 3): lengths as a stone of this length to width sees them, so that its cell is as long as it should be."""
    x, y, z = frame[:, 0], frame[:, 1], frame[:, 2]
    outer = lambda a: a[:, :, None] * a[:, None, :]  # noqa: E731
    return outer(x) / aspect[:, None, None] + outer(y) * aspect[:, None, None] + outer(z)


def cells(centre, frame, aspect, own: np.ndarray, push: np.ndarray, gap: float | np.ndarray, corner: float = 7.0) -> tuple[np.ndarray, np.ndarray]:
    """(cell, outline) radii of stones among their neighbours. ``own``: each one's wanted size, m2; ``push``, also an area:
    the one with more pushes the border away. ``corner``: how round the outline's corners are, 2 round to 20 sharp."""
    from scipy.spatial import KDTree

    n = len(centre)
    Q = _metric(frame, aspect)
    reach = REACH * np.sqrt(own / np.pi)
    # its own ellipse where no neighbour is
    free = reach[:, None] / np.sqrt(AROUND[None, :, 0] ** 2 / aspect[:, None] + AROUND[None, :, 1] ** 2 * aspect[:, None])
    c = np.full((n, NEAR, SIDES), np.inf)  # how far each border lies along each angle
    out = np.full((n, NEAR, SIDES), np.inf)
    if n > 1:
        k = min(NEAR, n - 1)
        far, at = KDTree(centre).query(centre, k + 1)
        far, at = far[:, 1:], at[:, 1:]
        w = push / np.pi
        for j in range(k):
            o = at[:, j]
            ok = np.einsum("ni,ni->n", frame[:, 2], frame[o, 2]) > 0.0  # not the other side of an ear
            d = centre[o] - centre
            flat = np.einsum("nij,nj->ni", frame[:, :2], d)  # over a bend the way is as long as the chord
            flat *= (np.linalg.norm(d, axis=1) / np.maximum(np.linalg.norm(flat, axis=1), 1e-12))[:, None]
            q = 0.5 * (Q + Q[o])
            q2 = np.einsum("nai,nij,nbj->nab", frame[:, :2], q, frame[:, :2])
            m = np.einsum("nab,nb->na", q2, flat)  # the border's normal, times 2
            dd = np.einsum("na,na->n", m, flat)
            # 0.15 to 0.85 of the way: a small stone beside a big one keeps its middle inside its cell
            share = np.clip(0.5 * (1 + (w - w[o]) / np.maximum(dd, 1e-18)), 0.15, 0.85)
            size = np.maximum(np.linalg.norm(m, axis=1), 1e-30)
            m, to = m / size[:, None], share * dd / size
            facing = m @ AROUND.T
            g = 0.5 * np.broadcast_to(gap, (n,))
            with np.errstate(divide="ignore", invalid="ignore"):
                hit = facing > 1e-6
                c[:, j] = np.where(hit & ok[:, None], to[:, None] / facing, np.inf)
                out[:, j] = np.where(hit & ok[:, None], np.maximum(to - g, 0.15 * to)[:, None] / facing, np.inf)
    cell = np.minimum(c.min(1), free)
    line = ((1.0 / np.concatenate([out, 0.96 * free[:, None]], 1)) ** corner).sum(1) ** (-1.0 / corner)
    return cell, np.minimum(line, 0.98 * cell)


def bends(centre, frame, radius, tree, p) -> np.ndarray:
    """(n, 5): the skin's own curve under each stone (``Stones.bend``) and its slope along and across, from the points of the skin round it."""
    k = min(24, len(p))
    at = tree.query(centre, k)[1].reshape(len(centre), k)
    d = np.einsum("nij,nkj->nki", frame, p[at] - centre[:, None])
    r = np.maximum(radius, 1e-6)[:, None]
    x, y, z = d[..., 0] / r, d[..., 1] / r, d[..., 2] / r
    A = np.stack([0.5 * x * x, x * y, 0.5 * y * y, x, y, np.ones_like(x)], -1) * np.exp(-0.5 * (x * x + y * y))[..., None]
    b = z * np.exp(-0.5 * (x * x + y * y))
    M = np.einsum("nka,nkb->nab", A, A) + 1e-3 * np.eye(6)
    return np.linalg.solve(M, np.einsum("nka,nk->na", A, b)[..., None])[:, :5, 0] / np.concatenate([r, r, r, 0 * r + 1, 0 * r + 1], 1)


def fitted(s: Stones, tree, p) -> Stones:
    """The stones with the skin's curve under them. One that would fold round what it lies on is made smaller, or goes."""
    own = (s.crisp > 1) & s.bend.any(1)  # a ridge was measured over all its length
    if own.any():
        rest = s.take(~own)
        return Stones.joined([s.take(own), fitted(rest, tree, p) if len(rest) else rest])
    r = np.sqrt(s.area / np.pi)
    slope = bends(s.centre, s.frame, r, tree, p)[:, 3:]
    up = _unit(s.frame[:, 2] - np.einsum("ni,nij->nj", np.clip(slope, -0.7, 0.7), s.frame[:, :2]))  # as the skin under all of it lies, not at one place
    frame = frames(up, s.frame[:, 0])
    b = bends(s.centre, frame, r, tree, p)[:, :3]
    most = np.where(s.crisp > 1, 1.2, TIGHT)  # (a ridge is made to go round)
    k = np.minimum(1, most / np.maximum(np.abs(b).max(1) * r, 1e-9))
    k = np.where((s.layer < 0) & (s.crisp > 1), np.maximum(k, 0.85), k)  # a sculpted one keeps its size and stands off a little
    b = np.clip(b, -(most / r)[:, None], (most / r)[:, None])
    keep = k > np.where(s.layer < 0, 0.3, 0.45)  # (what was copied or placed belongs there)
    out = Stones(**{**{f.name: getattr(s, f.name) for f in fields(s)}, "outline": s.outline * k[:, None], "height": s.height * k, "bend": b, "frame": frame})
    return out.take(keep)


@dataclass(frozen=True)
class Kinds:
    """What stones to grow: one row for each stone of the pattern, from which every new one is drawn."""

    size: np.ndarray  # m2
    aspect: np.ndarray
    turn: np.ndarray  # off the skin's own way, radians
    colour: np.ndarray  # (k, 3, 3)


def grow(skin: Skin, kinds: Kinds, gap: float | np.ndarray, corner: float, even: float | np.ndarray, seed: int, fixed: Stones | None = None, cover: float = 1.0) -> Stones:
    """Stones over ``skin``, drawn from ``kinds``, evened out till each has about its size. ``even``: 0 keeps the picture's spread of sizes, 1
    makes them alike. Both may be one for each layer of the skin. ``fixed`` ones stay where they are and the rest grows round them. ``cover``: the share of cells that hold a stone."""
    from scipy.spatial import KDTree

    if not len(skin.p) or not len(kinds.size):
        return Stones.none()
    rng = np.random.default_rng(seed)
    layers = int(skin.layer.max()) + 1
    gaps, evens = (np.broadcast_to(np.asarray(x, float), (max(layers, np.size(x)),)) for x in (gap, even))
    usual = np.median(kinds.size)
    mean = lambda pick, at: usual * (kinds.size[pick] / usual) ** (1 - evens[at])  # noqa: E731
    # a stone's cell is its size and half the gap round it
    round_ = lambda a, asp, g: CORNERS * np.pi * (np.sqrt(a / np.pi / asp) + 0.5 * g) * (np.sqrt(a / np.pi * asp) + 0.5 * g)  # noqa: E731
    pick0 = rng.integers(0, len(kinds.size), 4096)
    there = np.array([round_(mean(pick0, k), kinds.aspect[pick0], gaps[k]).mean() for k in range(layers)])[skin.layer]
    prob = skin.each / skin.size**2 / there
    if fixed is not None and len(fixed):  # where fixed ones lie there is no room
        far, near = KDTree(fixed.centre).query(skin.p)
        prob = np.where(far < np.sqrt(fixed.area[near] / np.pi) + 0.5 * gaps[skin.layer], 0, prob)
    n = int(round(float(prob.sum())))
    if not n:
        return Stones.none() if fixed is None else fixed
    first = rng.choice(len(skin.p), size=min(n, int((prob > 0).sum())), replace=False, p=prob / prob.sum())
    held = 0 if fixed is None else len(fixed)
    n = len(first)
    pick = rng.integers(0, len(kinds.size), n)
    lay = skin.layer[first].copy()
    c, nn, way, big = skin.p[first].copy(), skin.n[first].copy(), skin.along[first].copy(), skin.size[first].copy()
    aspect, turn = kinds.aspect[pick], kinds.turn[pick]
    if fixed is not None and held:
        f_asp, f_ang = shape_of(fixed.outline)
        c = np.concatenate([fixed.centre, c])
        nn = np.concatenate([fixed.frame[:, 2], nn])
        way = np.concatenate([np.cos(f_ang)[:, None] * fixed.frame[:, 0] + np.sin(f_ang)[:, None] * fixed.frame[:, 1], way])
        big = np.concatenate([np.ones(held), big])
        aspect, turn = np.concatenate([f_asp, aspect]), np.concatenate([np.zeros(held), turn])
    m = len(c)
    kept = round_(fixed.area, f_asp, gaps.mean()) if fixed is not None and held else np.zeros(0)
    tree = KDTree(skin.p)
    w = np.zeros(m)
    k = min(7, m)
    for step in range(STEPS):
        base = np.concatenate([kept, round_(mean(pick, lay), kinds.aspect[pick], gaps[lay])])
        target = base * big**2
        target = target * (skin.each.sum() / target.sum()) if not held else target
        fr = frames(nn, way, turn)
        Q = _metric(fr, aspect)
        at = KDTree(c).query(skin.p, k)[1].reshape(len(skin.p), k)
        best, who = np.full(len(skin.p), np.inf), np.zeros(len(skin.p), np.int64)
        q = (Q[:, 0, 0], Q[:, 1, 1], Q[:, 2, 2], 2 * Q[:, 0, 1], 2 * Q[:, 0, 2], 2 * Q[:, 1, 2])
        for j in range(k):
            o = at[:, j]
            x, y, z = (skin.p - c.take(o, 0)).T
            a = [e.take(o) for e in q]
            far = x * (a[0] * x + a[3] * y + a[4] * z) + y * (a[1] * y + a[5] * z) + a[2] * z * z - w.take(o)
            nx, ny, nz = nn.take(o, 0).T
            less = (far < best) & (nx * skin.n[:, 0] + ny * skin.n[:, 1] + nz * skin.n[:, 2] > 0)
            best = np.where(less, far, best)
            who = np.where(less, o, who)
        has = np.bincount(who, minlength=m).astype(float)
        got = np.bincount(who, skin.each, m)
        if step >= SETTLE:  # sizes come after the places are even: before, big ones only swallow others
            w = np.clip(w + 0.25 * (target - got) / np.pi, 0.1 * target / np.pi, 3 * target / np.pi)
        if step == STEPS - 1:
            break
        if step < STEPS - 12:  # one that got no room goes to where there is too much
            gone = held + np.nonzero(got[held:] < 0.3 * target[held:])[0]
            crowd = np.argsort(target - got)[: len(gone)]
            ok = got[crowd] > 1.5 * target[crowd]
            gone, crowd = gone[: ok.sum()], crowd[ok]
        mid = np.stack([np.bincount(who, skin.p[:, i] * skin.each, m) for i in range(3)], 1) / np.maximum(got, 1e-30)[:, None]
        avg = np.stack([np.bincount(who, skin.n[:, i], m) for i in range(3)], 1)
        move = has > 0
        move[:held] = False
        _far, i = tree.query(mid[move])
        c[move], way[move], big[move] = skin.p[i], skin.along[i], skin.size[i]
        lay[move[held:]] = skin.layer[i]
        nn[move] = avg[move] / np.maximum(np.linalg.norm(avg[move], axis=1, keepdims=True), 1e-30)
        if step < STEPS - 12 and len(gone):
            order = np.argsort(who, kind="stable")
            i = order[np.cumsum(has)[crowd].astype(int) - 1]  # a place in the crowd's cell
            c[gone], nn[gone], way[gone], big[gone] = skin.p[i], skin.n[i], skin.along[i], skin.size[i]
            lay[gone - held] = skin.layer[i]
            w[gone] = 0.0
    keep = has > 0
    fr = frames(nn, way, turn)
    # the cell's own share of room: what the weights settled at
    cell, line = cells(c, fr, aspect, base * big**2, np.pi * w, np.concatenate([np.full(held, gaps.mean()), gaps[lay]]), corner)
    keep &= area_of(line) > 0.12 * base * big**2
    keep[:held] = True
    if cover < 1:
        keep[held:] &= rng.random(m - held) < cover
    _far, i = tree.query(c)
    on = skin.layer[i]
    out = Stones(c, fr, line, cell, np.zeros(m), np.zeros((m, 3)), np.zeros((m, 3, 3)), rng.integers(1, 1 << 31, m), on)
    out.colour[held:] = kinds.colour[pick]
    if fixed is not None and held:
        ang = np.einsum("ni,ni->n", fr[:held, 0], fixed.frame[:, 1]), np.einsum("ni,ni->n", fr[:held, 0], fixed.frame[:, 0])
        cell[:held] = turned(cell[:held], np.arctan2(*ang))
        out.frame[:held], out.outline[:held] = fixed.frame, np.minimum(fixed.outline, 0.98 * cell[:held])
        out.cell[:held] = cell[:held]
        out.colour[:held], out.seed[:held], out.layer[:held] = fixed.colour, fixed.seed, fixed.layer
    return out.take(keep)
