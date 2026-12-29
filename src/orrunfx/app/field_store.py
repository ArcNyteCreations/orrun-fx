# SPDX-License-Identifier: GPL-3.0-or-later
"""The field view's brick store on the CPU: every field object is baked to a U1 brick store and packed for the GPU.

A field node's result is baked into a brick store (``orrunfx.unified.bricks``: 8^3 bricks of 8-bit distances,
coarser levels above, sharp-edge planes in level-0 cells) and the store is packed into three textures:

- ``atlas``: every brick of every level as a 9 x 9 x 9 slot of 8-bit distances, the 9th corner on each axis taken
  from the neighbour brick or the coarser level (``BrickStore.apron``), so the hardware's trilinear filter reads a
  cell exactly as the store's CPU read does;
- ``index``: per level, the box of brick coords it spans, each texel the brick's slot or -1 (levels stacked in z);
- ``edges``: per level-0 slot its range of sharp-edge records, and the records (2 or 3 planes, max or min).

The Vulkan viewport (``vk/``) traces these textures on the GPU; picking marches the same bricks on the CPU. The
mesher (``fields.mesh``) runs only for export (Shape to Mesh, Blender, USD). A first quick bake (``QUICK_CELLS``
across, no edge planes, ~0.1 s) is shown at once and while a handle drags; the full bake (``VIEW_CELLS`` across with
sharp edges) replaces it when it lands (docs/FIELD_MODELING.md "Field view"). (Was ``gl_field.py``; the OpenGL
program was removed with the OpenGL viewport.)
"""
import logging

import numpy as np

QUICK_CELLS = 96  # (field_nodes.PREVIEW_RESOLUTION) cells across the longest side: the first bake after an edit and every handle-drag frame
VIEW_CELLS = 256  # the full bake, with sharp-edge planes
STEPS = 256  # march steps per ray
LAYERS = 4  # surfaces Wire and X-ray show along one ray
MAX_LEVELS = 8
MAX_INDEX = 1 << 25  # texels of the level index (4 bytes each)
MAX_SLOTS = 1 << 21  # bricks in one atlas (729 bytes each)
MAX_EDGE_TEX = 4096  # width of the edge textures
GRID_LINES = 16  # Wire's brick-grid lines across the object


# ---------------------------------------------------------------- baking and packing (CPU)

def bake(field, cells: int, edges: bool):
    """The field as a brick store, ``cells`` level-0 cells along its longest side; sharp-edge planes with
    ``edges``. Made once per field and size, shared with the Spreadsheet's view (field_nodes.view_bricks)."""
    from ..core.field_nodes import view_bricks

    return view_bricks(field, cells, edges)


def _slot_grid(n: int) -> tuple[int, int, int]:
    a = max(1, int(np.ceil(n ** (1.0 / 3.0) - 1e-9)))
    return a, a, max(1, int(np.ceil(n / (a * a))))


def pack(store) -> dict:
    """The textures and uniforms the shader reads (see the module docstring). Raises TooBig when the store is too
    big to trace (the caller bakes coarser), NoSurface when it has no level-0 bricks."""
    from ..unified.bricks import BRICK, CREASE_SLACK, EDGE_PLANES, EDGE_RANGE, crease_through, oct_decode, steepest

    L = store.levels[:MAX_LEVELS]
    if not L or not len(L[0]):
        raise NoSurface("the field has no surface")
    n = [len(lv) for lv in L]
    total = int(sum(n))
    if total > MAX_SLOTS:
        raise TooBig(f"{total} bricks is more than the view traces ({MAX_SLOTS})")
    los, dims, zoff, z = [], [], [], 0
    for lv in L:
        c = lv.coord.astype(np.int64)
        lo, hi = c.min(0), c.max(0)
        los.append(lo)
        dims.append(hi - lo + 1)
        zoff.append(z)
        z += int(dims[-1][2])
    dims_a = np.asarray(dims)
    ix, iy = int(dims_a[:, 0].max()), int(dims_a[:, 1].max())
    if ix * iy * z > MAX_INDEX:
        raise TooBig("the field's bricks spread over too big a box to index")
    index = np.full((z, iy, ix), -1, np.int32)  # z, y, x (texture order)
    a = _slot_grid(total)
    atlas = np.zeros((a[2] * 9, a[1] * 9, a[0] * 9), np.uint8)
    slot, steep = 0, 1.0
    for li, lv in enumerate(L):
        c = lv.coord.astype(np.int64) - los[li]
        s = np.arange(slot, slot + len(lv))
        index[c[:, 2] + zoff[li], c[:, 1], c[:, 0]] = s
        apron = store.apron(li)  # (n, 9, 9, 9) [z, y, x]
        sx, sy, sz = s % a[0], (s // a[0]) % a[1], s // (a[0] * a[1])
        k = np.arange(9)
        atlas[(sz * 9)[:, None, None, None] + k[None, :, None, None],
              (sy * 9)[:, None, None, None] + k[None, None, :, None],
              (sx * 9)[:, None, None, None] + k[None, None, None, :]] = apron
        steep = max(steep, steepest(apron, store.band))
        slot += len(lv)
    # sharp edges (level 0): per slot (first record, count); records as 4 RGBA texels (3 planes + header)
    L0 = L[0]
    ec = np.asarray(L0.edge_cell, np.int64)
    ranges = np.zeros((n[0], 2), np.int32)
    recs = np.zeros((0, 4, 4), np.float32)
    if len(ec):
        row = ec // (BRICK ** 3)
        first = np.searchsorted(row, np.arange(n[0]))
        last = np.searchsorted(row, np.arange(n[0]), side="right")
        ranges[:, 0], ranges[:, 1] = first, last - first
        pl = np.asarray(L0.edge_planes)
        recs = np.zeros((len(ec), 4, 4), np.float32)
        for k in range(EDGE_PLANES):
            recs[:, k, :3] = oct_decode(pl[:, 1 + 3 * k:3 + 3 * k])
            recs[:, k, 3] = (pl[:, 3 + 3 * k].astype(np.float32) - 128) / 127 * np.float32(EDGE_RANGE * store.cell)
        recs[:, 3, 0] = ec % (BRICK ** 3)  # the cell in its brick (z*64 + y*8 + x)
        recs[:, 3, 1] = pl[:, 0] & 3  # planes used
        recs[:, 3, 2] = (pl[:, 0] >> 2) & 3  # bit 0: min (concave) or max (convex), bit 1: a saddle corner (EDGE_SADDLE)
        recs[:, 3, 3] = crease_through(pl, CREASE_SLACK)  # 0: a face cell beside a crease (no line for Wire)
    rest = None  # MPM: level-0 rest offsets (orrunfx.mpm.surface.REST_CHANNEL), 4^3 texels per slot
    ch = store.voxel_channels.get("rest_offset")
    if ch is not None and ch.side == 4 and "rest_offset" in L0.voxels:
        v = ch.decode(np.asarray(L0.voxels["rest_offset"])).reshape(n[0], 4, 4, 4, 3)  # [brick, z, y, x]
        rest = np.zeros((a[2] * 4, a[1] * 4, a[0] * 4, 4), np.float32)
        s0 = np.arange(n[0])
        sx, sy, sz = s0 % a[0], (s0 // a[0]) % a[1], s0 // (a[0] * a[1])
        k4 = np.arange(4)
        rest[(sz * 4)[:, None, None, None] + k4[None, :, None, None],
             (sy * 4)[:, None, None, None] + k4[None, None, :, None],
             (sx * 4)[:, None, None, None] + k4[None, None, None, :], :3] = v
    return {"index": index, "atlas": atlas, "slots": a, "rest": rest, "lo": [tuple(int(v) for v in x) for x in los],
            "dims": [tuple(int(v) for v in x) for x in dims], "zoff": zoff, "levels": len(L),
            "origin": tuple(float(v) for v in store.origin), "cell": float(store.cell), "band": float(store.band),
            "lip": float(max(min(store.lipschitz, steep), 1.0)), "ranges": _rows(ranges.astype(np.float32), 2),
            "records": _rows(recs.reshape(-1, 4), 4), "edges": int(len(ec))}


def _rows(a: np.ndarray, width: int) -> np.ndarray:
    """A (m, width) array as a 2D texture of MAX_EDGE_TEX texels per row: (rows, MAX_EDGE_TEX, width)."""
    m = max(1, len(a))
    rows = -(-m // MAX_EDGE_TEX)
    out = np.zeros((rows * MAX_EDGE_TEX, width), np.float32)
    out[:len(a)] = a
    return out.reshape(rows, MAX_EDGE_TEX, width)


def read_packed(packed: dict, p: np.ndarray) -> np.ndarray:
    """The shader's ``sdf`` on the CPU, from the packed textures alone (the tests' check that the upload reads like
    the store): finest level with a brick, trilinear in its 9^3 slot, level-0 sharp-edge cells from their planes."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    out = np.full(len(p), packed["band"] * packed["cell"] * (1 << (packed["levels"] - 1)))
    done = np.zeros(len(p), bool)
    atlas = packed["atlas"].astype(np.float64) / 255.0
    a = packed["slots"]
    recs = packed["records"].reshape(-1, 4)
    rng = packed["ranges"].reshape(-1, 2)
    for li in range(packed["levels"]):
        c = packed["cell"] * (1 << li)
        g = (p - np.asarray(packed["origin"])) / c
        lo, dims = np.asarray(packed["lo"][li]), np.asarray(packed["dims"][li])
        if li == packed["levels"] - 1:
            g = np.clip(g, lo * 8, (lo + dims) * 8 - 1e-3)
        b = np.floor(g / 8).astype(np.int64)
        ib = b - lo
        inside = (ib >= 0).all(1) & (ib < dims).all(1) & ~done
        idx = np.nonzero(inside)[0]
        if not len(idx):
            continue
        slot = packed["index"][ib[idx, 2] + packed["zoff"][li], ib[idx, 1], ib[idx, 0]]
        idx, slot = idx[slot >= 0], slot[slot >= 0]
        loc = np.clip(g[idx] - b[idx] * 8, 0, 8)
        s = np.stack([slot % a[0], (slot // a[0]) % a[1], slot // (a[0] * a[1])], 1) * 9
        i0 = np.minimum(np.floor(loc).astype(np.int64), 7)
        f = loc - i0
        acc = np.zeros(len(idx))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                         * (f[:, 2] if dz else 1 - f[:, 2]))
                    acc += w * atlas[s[:, 2] + i0[:, 2] + dz, s[:, 1] + i0[:, 1] + dy, s[:, 0] + i0[:, 0] + dx]
        d = (acc * 2 - 1) * packed["band"] * c
        if li == 0 and packed["edges"]:
            want = i0[:, 2] * 64 + i0[:, 1] * 8 + i0[:, 0]
            for k in range(len(idx)):
                first, n = int(rng[slot[k], 0]), int(rng[slot[k], 1])
                hit = [j for j in range(first, first + n) if int(recs[4 * j + 3, 0]) == want[k]]
                if not hit:
                    continue
                j = hit[0]
                cnt, how = int(recs[4 * j + 3, 1]), int(recs[4 * j + 3, 2])
                op, other = (min, max) if how & 1 else (max, min)
                rel = p[idx[k]] - (np.asarray(packed["origin"]) + (b[idx[k]] * 8 + i0[k] + 0.5) * c)
                dk = [float(recs[4 * j + q, :3] @ rel - recs[4 * j + q, 3]) for q in range(cnt)]
                d[k] = op(dk[0], other(dk[1:])) if how & 2 else op(dk)
        out[idx] = d
        done[idx] = True
    return out


CORE_RGB = (0.25, 0.255, 0.26)  # the base shape behind an assembly's parts


class LiveField:
    """What the viewport traces for a field node: the brick store, its packed textures and bounds, and the field
    itself (shape names for picking, the modeling tools' exact reads)."""

    __slots__ = ("field", "fine", "finer", "hi", "lip", "lo", "node", "packed", "paint", "pieces", "store")

    def __init__(self, node: str, field, store, packed: dict, fine: bool):
        self.node, self.field, self.store, self.packed, self.fine = node, field, store, packed, fine
        self.finer = None  # of a quick picture of the paint: gives the one with the fine paint (cooks it when it must)
        self.pieces: tuple = ()  # an assembly's solids (Part), traced one by one in place of ``packed``
        self.lip = packed["lip"] if packed else 1.0
        self.paint = _paint_of(field)  # what is painted on it, for the views that trace these bricks
        lo, hi = store.bounds()
        pad = 2.0 * store.cell
        self.lo = tuple(float(v) for v in np.asarray(lo) - pad)
        self.hi = tuple(float(v) for v in np.asarray(hi) + pad)


class Part:
    """One solid of an assembly (assembly/view.py) as it is traced: its own LiveField, and each place it stands at."""

    __slots__ = ("colour", "kind", "live", "material", "owners", "places")

    def __init__(self, live: LiveField, places, owners: tuple, kind: str, colour: tuple, material: str):
        self.live, self.places, self.owners, self.kind, self.colour = live, np.asarray(places, np.float64), owners, kind, colour
        self.material = material


def _assembly_live(node: str, field, fine: bool) -> LiveField | None:
    """The LiveField of an assembly: a store and textures for every solid, kept while its shape stays the same."""
    from ..assembly.nodes import pieces_of
    from ..assembly.view import joined, stores

    pieces = pieces_of(field)
    if not pieces:
        return None
    baked = stores(pieces, fine)
    live = LiveField(node, field, joined(baked), {}, all(b.fine for b in baked))
    out = []
    for b in baked:
        f, p = b.piece.field, b.piece
        own = f.cached(("piece_live", id(b.store)), lambda b=b, f=f: LiveField(node, f, b.store, pack(b.store), b.fine))
        own.paint = None
        out.append(Part(own, p.places, p.owners or (p.owner,) * len(p.places), p.kind, b.colour(), p.material))
    live.pieces = tuple(out)
    return live


def _paint_of(field):
    from .paint_view import of_field

    try:
        return of_field(field)
    except Exception:  # noqa: BLE001 - the shape still shows, plain
        logging.getLogger(__name__).exception("the paint of a field could not be read for the view")
        return None


class TooBig(ValueError):
    """The store has more bricks, or spreads over a bigger box, than one trace holds (bake coarser)."""


class NoSurface(ValueError):
    """The field has no surface to draw (everything cut away, or an empty recipe)."""


def live_field(node: str, field, fine: bool = True) -> LiveField | None:
    """A LiveField for a FieldModel: the full bake with ``fine``, else the quick one. A store too big to trace
    bakes coarser until it fits. None for no field, or one with no surface (nothing to draw)."""
    if field is None:
        return None
    from ..assembly.nodes import pieces_of
    from ..core.field_nodes import unpainted

    if pieces_of(field):
        return field.cached(("assembly_live", bool(fine)), lambda: _assembly_live(node, field, fine))
    shape = unpainted(field)  # paint never moves the surface: a brush stroke packs nothing
    cells = VIEW_CELLS if fine else QUICK_CELLS
    while True:
        store = bake(field, cells, fine)
        try:
            packed = shape.cached(("bricks_gl", int(cells), bool(fine)), lambda s=store: pack(s))
        except NoSurface:
            return None
        except TooBig:
            if cells <= 16:
                raise
            cells //= 2
            continue
        live = LiveField(node, field, store, packed, fine)
        if fine:
            shape.cached(("live_fine",), lambda: live)
        return live


def shown_live(field, node: str) -> LiveField | None:
    """The full bake of ``field`` if one was made already (a refresh keeps it instead of the quick one), for
    ``node``: two nodes can yield the same field object, and the bake names the node a modeling drag edits."""
    from ..core.field_nodes import unpainted

    live = getattr(unpainted(field), "_cache", {}).get(("live_fine",)) if field is not None else None
    if live is None and field is not None:
        live = getattr(field, "_cache", {}).get(("assembly_live", True))
    if live is None or (live.node == node and live.field is field):
        return live
    own = LiveField(node, field, live.store, live.packed, live.fine)
    own.pieces = live.pieces
    return own


def ray_hit(live: LiveField, o, d) -> float | None:
    """Distance along the unit ray (o, d) to where it first crosses the traced bricks (the CPU twin of the
    shader's march: samples every half cell, then bisects the first sign change), or None."""
    if live.pieces:
        got = part_hit(live, o, d)
        return None if got is None else got[0]
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    lo, hi = np.asarray(live.lo), np.asarray(live.hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(d == 0, 1e-300, d)
    a, b = (lo - o) * inv, (hi - o) * inv
    tn, tf = max(np.minimum(a, b).max(), 0.0), np.maximum(a, b).min()
    if tf <= tn:
        return None
    step = 0.5 * live.store.cell
    ts = np.arange(tn, tf + step, step)
    for s in range(0, len(ts), 4096):
        t = ts[max(s - 1, 0):s + 4096]
        f = live.store.distance(o + t[:, None] * d)
        if f[0] < 0 and s == 0:
            return float(t[0])  # starts inside
        cross = np.nonzero((f[:-1] >= 0) & (f[1:] < 0))[0]
        if len(cross):
            ta, tb = t[cross[0]], t[cross[0] + 1]
            for _ in range(40):
                m = 0.5 * (ta + tb)
                if live.store.distance((o + m * d)[None])[0] >= 0:
                    ta = m
                else:
                    tb = m
            return float(0.5 * (ta + tb))
    return None


def part_hit(live: LiveField, o, d, skip=(), moved=None) -> tuple[float, str, str] | None:
    """(distance, part id, kind) of the assembly's solid that the ray meets first. ``skip``: parts it goes through.
    ``moved``: where the view shows a part ((4, 4) by owner and kind), when it pulls them apart."""
    o, d = np.asarray(o, np.float64), np.asarray(d, np.float64)
    best = None
    for part in live.pieces:
        lo, hi = np.asarray(part.live.lo), np.asarray(part.live.hi)
        for M, owner in zip(part.places, part.owners, strict=True):
            if owner in skip:
                continue
            if moved is not None:
                M = moved(owner, part.kind) @ M
            a, b = (o - M[:3, 3]) @ M[:3, :3], d @ M[:3, :3]
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / np.where(b == 0, 1e-300, b)
            p, q = (lo - a) * inv, (hi - a) * inv
            near = max(np.minimum(p, q).max(), 0.0)
            if near >= np.maximum(p, q).min() or (best is not None and near >= best[0]):
                continue
            t = ray_hit(part.live, a, b)
            if t is not None and (best is None or t < best[0]):
                best = (t, owner, part.kind)
    return best


def shown_parts(live: LiveField, look=None, one=None) -> list[tuple[LiveField, tuple, list]]:
    """(solid, colour, [(4, 4) place]) of all an assembly shows. ``look``: Parts mode's (PartsMode.look), which hides,
    opens, moves and lights parts. ``one``: a colour for them all."""
    out = []
    for part in live.pieces:
        places: dict[tuple, list] = {}
        for M, who in zip(part.places, part.owners, strict=True):
            got = look(live.node, who, part.kind, part.colour) if look is not None else (part.colour, None)
            if got is None:
                continue
            rgb, move = got
            places.setdefault(tuple(rgb if one is None else one), []).append(M if move is None else move @ M)
        out += [(part.live, rgb, at) for rgb, at in places.items()]
    return out


def pick(live: LiveField, o, d, scene_hit: float | None = None) -> tuple[str | None, float | None]:
    """The field node that made the surface where the ray first meets the traced bricks, and the distance;
    (None, None) on a miss or when a scene object (``scene_hit``) is nearer."""
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    dist = ray_hit(live, o, d)
    if dist is None:
        return None, None
    if scene_hit is not None and scene_hit < dist:
        return None, None
    r = live.field.recipe()
    _, owner = r.evaluate((o + dist * d)[None])
    ids = r.shape_ids()
    i = int(owner[0])
    return (ids[i] if 0 <= i < len(ids) else None), dist


def surface_point(live: LiveField, o, d) -> np.ndarray | None:
    """Where the ray meets the traced bricks (a skin to groom on, a face to draw on), or None."""
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    t = ray_hit(live, o, d)
    return None if t is None else o + t * d


def grid_step(live: LiveField) -> float:
    """Wire's grid spacing: the brick side of the finest level with at most GRID_LINES bricks across the box."""
    ext = float(np.max(np.asarray(live.hi) - np.asarray(live.lo)))
    side = 8.0 * live.store.cell
    while ext / side > 1.5 * GRID_LINES:
        side *= 2.0
    return side
