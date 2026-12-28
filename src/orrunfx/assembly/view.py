# SPDX-License-Identifier: GPL-3.0-or-later
"""An assembly's bricks: each piece baked on its own at the detail it needs, a bolt once however many there are.

``stores`` answers the pieces with their stores; ``joined`` is one store that places them all, for picking, measuring and
the final render. A piece keeps its bricks for as long as its recipe stays the same (build.py), so changing one panel
bakes that panel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .build import Build, Piece

if TYPE_CHECKING:
    from ..unified.bricks import BrickStore

CELL = 0.002  # m: panels and ribs in the full view; thinner ones get finer cells
ROUGH = 0.004  # and in the quick one, while something moves
SMALL = {"bolt": 0.00025, "hinge": 0.00075, "leaf": 0.00075}
LAYERS = 2.5  # cells through a panel at least: with fewer the two faces run into one
MOST = 400  # cells along a piece at most in the view
FINEST = 1000  # and along a thin sheet, which needs more of them (build.THIN refuses what even these would miss)
COLOURS = {"steel": (0.47, 0.49, 0.50), "aluminium": (0.70, 0.71, 0.72), "titanium": (0.55, 0.52, 0.49), "spring_steel": (0.38, 0.40, 0.44),
           "sheet_steel": (0.52, 0.54, 0.55)}
BOLT_COLOUR = (0.66, 0.53, 0.34)


SPREAD, LAYER = 0.3, 0.12  # pulled right apart: how far parts go from the middle (x their distance), and between layers (x the size)
LAYERS_OUT = {"rib": 0.0, "leaf": 0.35, "hinge": 0.7, "panel": 1.0, "bolt": 1.7}


def spread(b: Build, amount: float) -> dict[tuple[str, str], np.ndarray]:
    """The exploded view: how far each solid, by (part, kind), is moved when the parts are pulled ``amount`` (0 to 1) apart. They
    leave the middle sideways and rise in the order they come off: bolts, panels, hinges, ribs. A bolt stays over its hole."""
    if not b.regions or not amount:
        return {}
    at = np.array([g.centre for g in b.regions.values()])
    lo, hi = at.min(0), at.max(0)
    size = float(np.linalg.norm(hi - lo)) + 2.0 * max(float(g.half[:2].max()) for g in b.regions.values())
    out = {}

    def put(key, kind, over, n):
        g = b.regions.get(over)
        side = np.zeros(3) if g is None else SPREAD * (g.centre - 0.5 * (lo + hi))
        out[key, kind] = amount * (side + LAYER * size * LAYERS_OUT[kind] * np.asarray(n, float))

    for k in b.ribs:
        put(k, "rib", k, b.regions[k].axes[:, 2])
    for k in b.panels:
        for kind in ("panel", "hinge", "leaf"):
            put(k, kind, k, b.regions[k].axes[:, 2])
    for k, h in b.held.items():
        over = h["panel"] or next(iter(h["ribs"]), "")
        put(k, "bolt", over, b.regions[over].axes[:, 2] if over else h["n"])
    return out


@dataclass
class Baked:
    piece: Piece
    store: BrickStore
    fine: bool

    def colour(self) -> tuple:
        return BOLT_COLOUR if self.piece.kind == "bolt" else COLOURS.get(self.piece.material, (0.62, 0.60, 0.58))


def cell_of(p: Piece, fine: bool, cell: float | None = None) -> float:
    if p.kind in SMALL:
        return SMALL[p.kind]
    lo, hi = p.field.bounds()
    c = (CELL if fine else ROUGH) if cell is None else cell
    long = float(np.max(hi - lo))
    c = max(c, long / MOST) if cell is None else c
    return max(min(c, p.thick / LAYERS), long / FINEST) if p.thick > 0 else c


def bake(p: Piece, fine: bool, cell: float | None = None):
    """The piece's store, made once for each cell. The quick one finds no sharp edges."""
    from ..unified.bricks import EDGE_ANGLE, BrickStore

    c = cell_of(p, fine, cell)
    edges = EDGE_ANGLE if fine else None
    return p.field.cached(("piece", round(c, 7), fine), lambda: BrickStore.from_field(p.field, c, edges=edges))


def baked(p: Piece) -> bool:
    """Whether the full store is there already."""
    return ("piece", round(cell_of(p, True), 7), True) in p.field._cache


def stores(pieces: list[Piece], fine: bool) -> list[Baked]:
    """Every piece with its bricks: the full ones where they are there already or ``fine`` asks for them."""

    def one(p):
        full = fine or baked(p)
        return Baked(p, bake(p, full), full)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, pieces))


def joined(parts: list[Baked]):
    """One store that places every piece's own."""
    from ..unified.bricks import BrickStore

    first = parts[0].store
    out = BrickStore(origin=np.zeros(3), cell=min(b.store.cell for b in parts), levels=[], band=first.band)
    for b in parts:
        out.instance(b.store, b.piece.places)
    return out


# what each material is drawn as in Rendered and the final picture (look/__init__.py's library)
LOOKS = {"steel": "steel", "aluminium": "anodized_aluminium", "titanium": "titanium", "spring_steel": "spring_steel", "sheet_steel": "brushed_steel"}
BOLT_LOOK = "brass"


def items(f, name: str) -> list[tuple[str, object, np.ndarray, str | None]] | None:
    """(name, store, 4x4 place, material) of every solid the field is drawn as in the full picture; None for a field with
    no assembly in it. A body beside the parts has no material of its own."""
    from .nodes import pieces_of

    pieces = pieces_of(f)
    if not pieces:
        return None
    out = []
    for b in stores(pieces, True):
        p = b.piece
        look = BOLT_LOOK if p.kind == "bolt" else LOOKS.get(p.material, p.material or None)
        many = p.owners or (p.owner,) * len(p.places)
        for i, (M, owner) in enumerate(zip(p.places, many, strict=True)):
            out.append((f"{name}.{owner}.{p.kind}.{i}", b.store, M, look))
    return out


def nbytes(parts: list[Baked]) -> int:
    """What the bricks take, each store counted once."""
    seen = {id(b.store): b.store for b in parts}
    return sum(sum(s.nbytes().values()) for s in seen.values())
