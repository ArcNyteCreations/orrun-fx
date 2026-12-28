# SPDX-License-Identifier: GPL-3.0-or-later
"""An assembly's bricks: each piece baked on its own at the detail it needs, a bolt once however many there are.

``stores`` answers the pieces with their stores; ``joined`` is one store that places them all, for picking, measuring and
the final render. A piece keeps its bricks for as long as its recipe stays the same (build.py), so changing one panel
bakes that panel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .build import Piece

CELL = 0.002  # m: panels and ribs in the full view; thinner ones get finer cells
ROUGH = 0.004  # and in the quick one, while something moves
SMALL = {"bolt": 0.00025, "hinge": 0.00075, "leaf": 0.00075}
LAYERS = 2.5  # cells through a panel at least: with fewer the two faces run into one
MOST = 400  # cells along a piece at most in the view
COLOURS = {"steel": (0.47, 0.49, 0.50), "aluminium": (0.70, 0.71, 0.72), "titanium": (0.55, 0.52, 0.49), "spring_steel": (0.38, 0.40, 0.44),
           "sheet_steel": (0.52, 0.54, 0.55)}
BOLT_COLOUR = (0.66, 0.53, 0.34)


@dataclass
class Baked:
    piece: Piece
    store: object
    fine: bool

    def colour(self) -> tuple:
        return BOLT_COLOUR if self.piece.kind == "bolt" else COLOURS.get(self.piece.material, (0.62, 0.60, 0.58))


def cell_of(p: Piece, fine: bool, cell: float | None = None) -> float:
    if p.kind in SMALL:
        return SMALL[p.kind]
    lo, hi = p.field.bounds()
    c = (CELL if fine else ROUGH) if cell is None else cell
    c = max(c, float(np.max(hi - lo)) / MOST) if cell is None else c
    return min(c, p.thick / LAYERS) if p.thick > 0 else c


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


def items(f, name: str, matrix=None) -> list[tuple[str, object, np.ndarray, str | None]] | None:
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
            out.append((f"{name}.{owner}.{p.kind}.{i}", b.store, M if matrix is None else np.asarray(matrix) @ M, look))
    return out


def nbytes(parts: list[Baked]) -> int:
    """What the bricks take, each store counted once."""
    seen = {id(b.store): b.store for b in parts}
    return sum(sum(s.nbytes().values()) for s in seen.values())
