# SPDX-License-Identifier: GPL-3.0-or-later
"""A picture of a garment's flat pattern for an agent to look at (the image convention of ``core.vision``).

Panels sit where the 2D pattern window shows them, each edge numbered, seams drawn in one colour on both of
their edges and labelled S0, S1, ... as ``describe_pattern`` numbers them, free edges thin. Suggested seams
(from ``auto_sew``) are dashed lines between the two edges, labelled ?0, ?1, ... The caption says the same
in words, for models that read text better than pixels.
"""

from __future__ import annotations

import numpy as np

from . import edit as E
from . import pattern as PT

# the 2D window's seam colours (app.cloth_view.SEAM_COLOURS), repeated so this module never needs the app
SEAM_COLOURS = ("#ffb347", "#5fd4b4", "#f59ac8", "#7fb2ff", "#c9e265", "#ff7f6e", "#b78cff", "#4cd2e6",
                "#ffd94d", "#9be3a7", "#ff9fd0", "#9fb4ff")  # fmt: skip
FABRIC = "#5a5f66"
SUGGEST = "#ffffff"


def _edges(panel, off) -> list[np.ndarray]:
    p = np.asarray(panel.outline, float)
    cm = PT._curve_map(panel.curves, len(p))
    return [PT._edge_dense(p[i], p[(i + 1) % len(p)], cm.get(i), 48) + off for i in range(len(p))]


def render(garment, width: int = 1024, path=None, suggestions=None) -> dict:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF

    from ..render import preview as R

    R.ensure_qt()
    lay = E.layouts(garment)
    polys = {p.name: PT.outline_polygon(p.outline, p.curves) + np.asarray(lay[p.name]) for p in garment.panels}
    if polys:
        allp = np.concatenate(list(polys.values()))
        lo, hi = allp.min(0), allp.max(0)
    else:
        lo, hi = np.zeros(2), np.ones(2)
    pad = 0.08 * max(float((hi - lo).max()), 0.1)
    lo, hi = lo - pad, hi + pad
    span = hi - lo
    head = 28
    w, h = R.clamp_size(width, None, aspect=max(0.6, min(2.5, span[0] / max(span[1], 1e-6))))
    s = min(w / span[0], (h - head) / span[1])
    ox = (w - span[0] * s) / 2

    def at(q):
        return QPointF(float(ox + (q[0] - lo[0]) * s), float(head + (hi[1] - q[1]) * s))  # v up

    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor(R.BG_BOTTOM))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    # a 10 cm grid, so sizes read off the picture
    p.setPen(QPen(QColor(R.GRID), 1))
    for x in np.arange(np.floor(lo[0] * 10) / 10, hi[0], 0.1):
        p.drawLine(at((x, lo[1])), at((x, hi[1])))
    for y in np.arange(np.floor(lo[1] * 10) / 10, hi[1], 0.1):
        p.drawLine(at((lo[0], y)), at((hi[0], y)))
    small, big = QFont(), QFont()
    small.setPixelSize(max(10, min(14, w // 80)))
    big.setPixelSize(max(12, min(18, w // 60)))
    big.setBold(True)
    sewn: dict[tuple[str, int], int] = {}
    for i, sm in enumerate(garment.seams):
        sewn[(sm.a, sm.a_edge)] = sewn[(sm.b, sm.b_edge)] = i
    mids: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for pi, panel in enumerate(garment.panels):
        off = np.asarray(lay[panel.name])
        poly = polys[panel.name]
        p.setPen(QPen(QColor(R.TEXT_DIM), 1.2))
        p.setBrush(QColor(FABRIC))
        p.drawPolygon(QPolygonF([at(q) for q in poly]))
        centre = poly.mean(0)
        for e, pts in enumerate(_edges(panel, off)):
            k = sewn.get((panel.name, e))
            col = QColor(SEAM_COLOURS[k % len(SEAM_COLOURS)]) if k is not None else QColor(R.TEXT)
            p.setPen(QPen(col, 4.0 if k is not None else 1.4, Qt.SolidLine, Qt.RoundCap))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([at(q) for q in pts]))
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            m = np.array([np.interp(arc[-1] / 2, arc, pts[:, j]) for j in range(2)])
            inward = centre - m
            inward /= max(float(np.linalg.norm(inward)), 1e-9)
            mids[(panel.name, e)] = (m, inward)
            label = str(e) if k is None else f"{e}·S{k}"
            q = at(m + inward * (18 / s))
            p.setFont(small)
            p.setPen(QColor(col if k is not None else R.TEXT_DIM))
            p.drawText(QRectF(q.x() - 30, q.y() - 9, 60, 18), Qt.AlignCenter, label)
        p.setFont(big)
        p.setPen(QColor(R.TEXT))
        c = at(centre)
        p.drawText(QRectF(c.x() - 120, c.y() - 12, 240, 24), Qt.AlignCenter, panel.name)
        p.setFont(small)
        p.setPen(QColor(R.TEXT_DIM))
        p.drawText(QRectF(c.x() - 120, c.y() + 10, 240, 18), Qt.AlignCenter, panel.material)
    for i, sg in enumerate(suggestions or ()):
        a, b = mids.get((sg["a"], sg["a_edge"])), mids.get((sg["b"], sg["b_edge"]))
        if a is None or b is None:
            continue
        p.setPen(QPen(QColor(SUGGEST), 1.6, Qt.DashLine))
        p.drawLine(at(a[0]), at(b[0]))
        mid = at(a[0] + (b[0] - a[0]) * (0.3 + 0.4 * (i % 2)))  # alternate, so labels of parallel lines part
        p.setFont(small)
        p.drawText(QRectF(mid.x() - 40, mid.y() - 9, 80, 18), Qt.AlignCenter, f"?{i} {sg['score']:.2f}")
    free = [f"{n}:{e}" for (n, e) in mids if (n, e) not in sewn]
    caption = (f"pattern of {garment.name}: {len(garment.panels)} panels, {len(garment.seams)} seams"
               + (f", {len(suggestions)} suggested (dashed)" if suggestions else "")
               + f"; 10 cm grid; free edges: {', '.join(free) if free else 'none'}")  # fmt: skip
    p.setFont(small)
    p.setPen(QColor(R.TEXT))
    p.drawText(QRectF(8, 4, w - 16, head - 6), Qt.AlignVCenter | Qt.AlignLeft, caption[:180])
    p.end()
    return R.save(img, R.out_path(path, "pattern"), caption, garment=garment.name)
