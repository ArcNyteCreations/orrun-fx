# SPDX-License-Identifier: GPL-3.0-or-later
"""Zones in the Graph (node networks N4, core/zones.py).

A zone is drawn as one tinted region behind its start, the nodes it runs and its end, with a header line that
says what it does and how its last cook went: ``FOR EACH PIECE · 384 runs · 0.9 ms each · the nodes inside run
once per piece`` (the plan's full-view mockup). The wire that pairs start and end is not drawn: the region is
the pairing. Zones inside zones nest, the outer one drawn first. Colours are DECOR_TOKENS (render/node_look.py).
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QPainter, QPainterPath, QPen

from ..core import nodegraph  # noqa: F401  (first: it loads the node modules in the order they need)
from ..core import zones as Z
from ..render import node_look as L

PAD, HEAD = 22.0, 30.0
NOTE = {"foreach": "the nodes inside run once per {over}", "repeat": "each pass works on the last one's result",
        "simulation": "the nodes inside take the state one frame on"}


def _c(key: str):
    return L.colour({**L.NODE_TOKENS, **L.DECOR_TOKENS}, key)


def _reach(links: dict[str, list[str]], start: str) -> set[str]:
    seen, stack = set(), [start]
    while stack:
        for y in links.get(stack.pop(), ()):
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return seen


def find(graph: dict) -> list[dict]:
    """The zones of a shown level (describe_graph's nodes and edges): kind, start, end and the nodes between,
    outermost first."""
    edges = graph.get("edges", [])
    if not any(e.get("in") == "zone" for e in edges):  # most graphs have none: no maps of 50k nodes then
        return []
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    succ: dict[str, list[str]] = {}
    pred: dict[str, list[str]] = {}
    for e in graph.get("edges", []):
        succ.setdefault(e["from"], []).append(e["to"])
        pred.setdefault(e["to"], []).append(e["from"])
    out = []
    for e in graph.get("edges", []):
        end = nodes.get(e["to"])
        if e.get("in") != "zone" or end is None or end.get("type") not in Z.END or e["from"] not in nodes:
            continue
        body = (_reach(succ, e["from"]) & _reach(pred, e["to"])) - {e["from"], e["to"]}
        out.append({"kind": Z.END[end["type"]], "begin": e["from"], "end": e["to"], "body": body,
                    "over": nodes[e["from"]].get("params", {}).get("over", "piece")})
    out.sort(key=lambda z: -len(z["body"]))
    return out


def is_zone_wire(edge: dict, nodes: dict) -> bool:
    """True for a zone's pairing wire, also where it crosses a subnet edge (then only ``real`` names the zone
    socket; only zone nodes have sockets named "zone")."""
    real = edge.get("real") or edge
    return real.get("in") == "zone" or (edge.get("in") == "zone" and nodes.get(edge.get("to"), {}).get("type") in Z.END)


def title(z: dict, begin: dict | None = None) -> str:
    if z["kind"] == "foreach":
        return f"FOR EACH {str(z['over']).upper()}"
    if z["kind"] == "repeat":
        n = (begin or {}).get("params", {}).get("iterations")
        return "REPEAT" if n is None else f"REPEAT ×{n}"
    p = (begin or {}).get("params", {})
    return "SIMULATION" + (f" · from frame {p['start']}" if "start" in p else "")


def rect(z: dict, items: dict) -> QRectF | None:
    r = None
    for k in (z["begin"], z["end"], *z["body"]):
        it = items.get(k)
        if it is None:
            continue
        b = it.sceneBoundingRect()
        r = b if r is None else r.united(b)
    return None if r is None else r.adjusted(-PAD, -PAD - HEAD, PAD, PAD)


def paint(p: QPainter, zones: list[dict], items: dict, status: dict, nodes: dict) -> list[tuple[QRectF, dict]]:
    """Draw every zone (scene coordinates, under the nodes); returns (header rect, zone) for clicks and tests."""
    hits = []
    t = {**L.NODE_TOKENS, **L.DECOR_TOKENS}
    for z in zones:
        r = rect(z, items)
        if r is None:
            continue
        sim = z["kind"] == "simulation"
        path = QPainterPath()
        cut = 10.0
        path.moveTo(r.left() + cut, r.top())
        path.lineTo(r.right(), r.top())
        path.lineTo(r.right(), r.bottom())
        path.lineTo(r.left(), r.bottom())
        path.lineTo(r.left(), r.top() + cut)
        path.closeSubpath()
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillPath(path, _c("zone.sim.fill" if sim else "zone.fill"))
        p.setPen(QPen(_c("zone.sim.edge" if sim else "zone.edge"), 1.2))
        p.drawPath(path)
        # bold corner brackets: the zone is a landmark, readable when the header's words are too small
        arm = min(34.0, r.width() / 4, r.height() / 4)
        p.setPen(QPen(_c("zone.sim.bracket" if sim else "zone.bracket"), 3.5, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
        p.drawPolyline([QPointF(r.left(), r.top() + cut + arm), QPointF(r.left(), r.top() + cut),
                        QPointF(r.left() + cut, r.top()), QPointF(r.left() + cut + arm, r.top())])  # the cut corner
        for cx, cy, sx, sy in ((r.right(), r.top(), -1, 1), (r.left(), r.bottom(), 1, -1),
                               (r.right(), r.bottom(), -1, -1)):
            p.drawPolyline([QPointF(cx, cy + sy * arm), QPointF(cx, cy), QPointF(cx + sx * arm, cy)])
        st = status.get(z["end"], {})
        bad = st.get("error") or st.get("upstream_error")
        x, y = r.left() + 14, r.top() + 8
        parts = [(title(z, nodes.get(z["begin"])), "zone.title", False)]
        run = st.get("zone")
        if run and run.get("passes"):
            n, ms = run["passes"], run.get("ms", 0.0)
            unit = "frames run" if sim else ("run" if n == 1 else "runs")
            parts += [(" · ", "zone.note", False), (f"{n:,}".replace(",", " "), "zone.count", True),
                      (f" {unit}", "zone.note", False)]
            if not sim and ms:
                parts += [(" · ", "zone.note", False), (L._ms(ms / n), "zone.count", True),
                          (" each", "zone.note", False)]
        note = NOTE[z["kind"]].format(over=z["over"])
        parts += [(" · ", "zone.note", False), ("does not cook: see its end" if bad else note,
                                                "zone.broken" if bad else "zone.note", False)]
        head = QRectF(r.left(), r.top(), r.width(), HEAD)
        for text, key, mono in parts:
            f = L.font(t, L.SIZES["type"], mono=mono, bold=key == "zone.title")
            p.setFont(f)
            p.setPen(_c(key))
            w = QFontMetricsF(f).horizontalAdvance(text)
            if x + w > r.right() - 8:
                break
            p.drawText(QRectF(x, y, w + 2, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            x += w
        p.restore()
        hits.append((head, z))
    return hits


def header_at(hits: list[tuple[QRectF, dict]], pt: QPointF) -> dict | None:
    for r, z in reversed(hits):
        if r.contains(pt):
            return z
    return None
