# SPDX-License-Identifier: GPL-3.0-or-later
"""The Field Parts node: a hull in, an assembly of closed parts on it out (docs/plans/parts-tab.md)."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from ..core.nodegraph import GraphError, ParamSpec, Socket, node
from ..fields.core.sdf import rotation_matrix
from ..fields.model import FieldError, FieldModel
from . import spec as S
from .build import Build, Piece, kept, place, whole


def assembly_of(f: FieldModel | None) -> Build | None:
    """The assembly a Field Parts node put on its field (None for any other field)."""
    return None if f is None else f.cached("assembly", lambda: None)


def pieces_of(f: FieldModel | None) -> list | None:
    """The solids the field is made of, to bake and draw each on its own: an assembly's, also once it is moved, repeated
    or joined with other shapes. None for a field with no assembly in it, or one that changes the shape of it (a cut, a
    blend, another size): that one is baked whole."""
    if f is None or not any("assembly" in n for n in f._nodes.values()):
        return None
    return f.cached("assembly_pieces", lambda: _placed(f))


def _placed(f: FieldModel) -> list | None:
    nodes = f._nodes
    got: dict[str, tuple] = {}  # what stands somewhere -> (its pieces, its places)

    def walk(nid: str, M: np.ndarray) -> bool:
        n = nodes[nid]
        t = n.get("transform")
        mark = n.get("assembly")
        if mark in _PIECES and not t:
            got.setdefault(nid, (_PIECES[mark], []))[1].append(M)
            return True
        kind = n["kind"]
        under = _below(nodes, nid)
        if not any("assembly" in nodes[k] for k in under):  # a shape of its own, beside the parts
            own = kept("body", {k: nodes[k] for k in sorted(under)}, nid)
            got.setdefault(nid, ([Piece(nid, nid, "body", own, np.eye(4)[None], "")], []))[1].append(M)
            return True
        if t:
            if abs(float(t.get("scale", 1.0)) - 1.0) > 1e-9:
                return False
            M = M @ place(rotation_matrix(t.get("rotate", (0, 0, 0))), t.get("translate", (0, 0, 0)))
        if kind == "union" and n.get("blend", "sharp") == "sharp":
            return all(walk(c, M) for c in n["children"])
        if kind == "array":
            return all(walk(n["child"], M @ place(np.eye(3), i * np.asarray(n["step"], float))) for i in range(int(n["count"])))
        if kind == "radial":
            turn = np.zeros(3)
            for i in range(int(n["count"])):
                turn[int(n.get("axis", 2))] = 360.0 * i / int(n["count"])
                if not walk(n["child"], M @ place(rotation_matrix(turn), np.zeros(3))):
                    return False
            return True
        if kind == "scatter":
            return all(abs(q[3] - 1.0) < 1e-9 and walk(n["child"], M @ place(rotation_matrix(q[4:7]), q[:3])) for q in n["instances"])
        return False

    if not walk(f._root, np.eye(4)):
        return None
    out = []
    for pieces, at in got.values():
        if len(at) == 1 and np.array_equal(at[0], np.eye(4)):
            out += pieces
            continue
        T = np.stack(at)
        for p in pieces:
            own = p.owners or (p.owner,) * len(p.places)
            out.append(replace(p, places=(T[:, None] @ p.places[None]).reshape(-1, 4, 4), owners=own * len(T)))
    return out


def _below(nodes: dict, nid: str) -> set:
    out, todo = set(), [nid]
    while todo:
        k = todo.pop()
        if k not in out:
            out.add(k)
            n = nodes[k]
            todo += [*n.get("children", ()), *([n["child"]] if "child" in n else ())]
    return out


_PIECES: OrderedDict[str, list] = OrderedDict()  # the pieces of the assemblies cooked last, by their mark
_PIECES_MOST = 256


@node("field_parts", "Field Parts", "field", "field", inputs=[Socket("field", "field")], outputs=[Socket("field", "field")],
      params={"parts": ParamSpec("Parts", text=True, max_len=20_000_000,
                                 help="The panels, bolts, ribs and hinges as data (the Parts workspace draws them)")},
      defaults={"parts": S.dumps(S.empty())},
      summary="Panels, ribs, bolts and hinges on the base shape")
def _parts(ctx, inputs, p):
    """Builds real parts on a hull: closed panels with a thickness and set gaps, ribs behind them, bolts that cut their own
    holes through all they join, and hinges. The hull itself is only the shape they follow. With no parts yet it passes the
    hull through. Each panel and rib is a physical part for Field to Physical."""
    f = inputs.get("field")
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'field'")
    try:
        a = S.parse(p["parts"])
        b = Build(f, a)
        pieces = b.pieces()
        mark = hashlib.sha1(f"{f.key()} {p['parts']}".encode()).hexdigest()
        if pieces:
            out = whole(ctx.node_id, pieces, mark)
        elif b.panels or b.ribs:  # every part is pulled off: nothing is there, and the hull is no part
            ball = {"kind": "sphere", "radius": 0.001}
            out = FieldModel({"a": ball, "b": {**ball, "radius": 0.002}, "none": {"kind": "subtract", "children": ["a", "b"]}}, "none")
        else:
            out = FieldModel(f.nodes, f.root, f.tags)
    except (S.AssemblyError, FieldError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    out.cached("assembly", lambda: b)
    if pieces:
        _PIECES[mark] = pieces
        _PIECES.move_to_end(mark)
        while len(_PIECES) > _PIECES_MOST:
            _PIECES.popitem(last=False)
    return {"field": out}
