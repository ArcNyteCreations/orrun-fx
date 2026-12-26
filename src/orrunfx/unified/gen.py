# SPDX-License-Identifier: GPL-3.0-or-later
"""Copy-on-write generations of a brick store's shape, and edits on the bricks they dirty (docs/BRICK_EDITS.md).

A ``BrickGen`` is one immutable version of a store's shape: its grid and, per level, a page table of canonical
chunks (the bricks whose Morton key shares ``key >> 9``), each holding sorted keys and one page per
brick (512 u8 distances, then at level 0 its sharp-edge records: u16 local cell + the 10 plane bytes). An edit
returns a new generation that shares every chunk and page it did not change, so undo steps, the node cache and
the GPU uploader can all hold generations at once at the cost of the pages that differ.

The generation itself is compiled (``orrunfx_core.BrickGen``, native/orrunfx-core/src/gen.rs); this module makes one
from a store, turns it back, checks brushes and keeps track of the generations something holds.
"""

from __future__ import annotations

import weakref

import numpy as np

from ..core import native
from . import bricks as B

PAGE = 512
BRUSHES = ("sphere", "box", "capsule")
EDIT_OPS = ("union", "subtract", "intersect", "offset")


# -- keys ---------------------------------------------------------------------------------------------------------
def _compact(v: np.ndarray) -> np.ndarray:
    v = v & np.uint64(0x1249_2492_4924_9249)
    v = (v | (v >> np.uint64(2))) & np.uint64(0x10C3_0C30_C30C_30C3)
    v = (v | (v >> np.uint64(4))) & np.uint64(0x100F_00F0_0F00_F00F)
    v = (v | (v >> np.uint64(8))) & np.uint64(0x1F_0000_FF00_00FF)
    v = (v | (v >> np.uint64(16))) & np.uint64(0x1F_0000_0000_FFFF)
    return (v | (v >> np.uint64(32))) & np.uint64(0x1F_FFFF)


def unmorton(k: np.ndarray) -> np.ndarray:
    """Brick coords (n, 3) int64 of Morton keys (inverse of ``bricks.morton``)."""
    k = np.asarray(k, np.uint64)
    return np.stack([_compact(k), _compact(k >> np.uint64(1)), _compact(k >> np.uint64(2))], -1).astype(np.int64)


# -- brushes ------------------------------------------------------------------------------------------------------
def check_brush(brush: dict, op: str = "union") -> dict:
    """A brush for edit ``op`` with plain float fields; refuses unknown kinds and bad sizes."""
    k = brush.get("kind")
    if k not in BRUSHES:
        raise ValueError(f"brush kind must be one of {BRUSHES}, got {k!r}")
    if op == "offset" and k == "box":  # the core would read the box as a capsule
        raise ValueError("a sculpt dab (offset) needs a sphere or capsule brush")
    out: dict = {"kind": k}
    for f in {"sphere": ("centre",), "box": ("centre", "half"), "capsule": ("a", "b")}[k]:
        v = [float(x) for x in brush[f]]
        if len(v) != 3 or not np.isfinite(v).all():
            raise ValueError(f"brush {f} must be 3 finite numbers")
        out[f] = tuple(v)
    if k == "box":
        if min(out["half"]) <= 0:
            raise ValueError("box half sizes must be positive")
        out["round"] = float(brush.get("round", 0.0))
        if not 0 <= out["round"] <= min(out["half"]):
            raise ValueError("box round must be between 0 and its smallest half size")
    else:
        out["radius"] = float(brush["radius"])
        if not (out["radius"] > 0 and np.isfinite(out["radius"])):
            raise ValueError("brush radius must be positive")
    return out


def to_store(gen, name: str = "") -> B.BrickStore:
    """A ``BrickStore`` holding a generation's shape : levels, sharp edges, grid."""
    st = B.BrickStore(np.array(gen.origin, np.float64), gen.cell, band=gen.band, lipschitz=gen.lipschitz,
                      dense_top=gen.dense_top, top=tuple(gen.top), top0=tuple(gen.top0), name=name,
                      edge_angle=gen.edge_angle)
    st.levels = [B.Level(*gen.level(lv)) for lv in range(gen.levels)]
    if st.levels:
        st.levels[0].edge_cell, st.levels[0].edge_planes = gen.edges()
    return st


LIVE: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # content hash -> a generation someone holds


def remember(g) -> None:
    """Let ``lookup`` find generation ``g`` by its content hash while anything (an engine, an undo step, a cache)
    holds it: how a Sculpt Layer node's cook finds the generations its ``gens`` parameter names without replaying."""
    try:
        LIVE[g.hash()] = g
    except TypeError:  # pragma: no cover - a build without weak references: the cook replays instead
        pass


def lookup(h: str):
    """A held generation by content hash, or None."""
    return LIVE.get(h)


def new_gen(store: B.BrickStore):
    """A generation of ``store``'s shape (``orrunfx_core.BrickGen``)."""
    L0 = store.levels[0] if store.levels else None
    return native.core("BrickGen").BrickGen(
        [float(x) for x in store.origin], float(store.cell), float(store.band), float(store.lipschitz), bool(store.dense_top),
        [int(x) for x in store.top0], [int(x) for x in store.top], -1.0 if store.edge_angle is None else float(store.edge_angle),
        [np.ascontiguousarray(L.coord, np.int32) for L in store.levels], [np.ascontiguousarray(L.sdf, np.uint8) for L in store.levels],
        np.ascontiguousarray(L0.edge_cell if L0 is not None else np.zeros(0), np.uint32),
        np.ascontiguousarray(L0.edge_planes if L0 is not None else np.zeros((0, B.EDGE_BYTES)), np.uint8))
