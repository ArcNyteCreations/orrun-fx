# SPDX-License-Identifier: GPL-3.0-or-later
"""The network layer of the node editor (node networks N3): path bar, help card, shot inset, settings to drag.

NodeView (node_editor.py) shows one level of the graph at a time (core/nets.py ``view``) and draws these over
it in viewport pixels, so they stay put while the network pans and zooms:

- the path bar (top left): ``Scene › Harbour › Sea wall``, a click goes to that level, and what the level holds
  (nodes, cook time); inside an asset it says read only and offers Edit; inside an asset being edited it offers
  Save as the next version and Put back;
- the help card (F1 over a node): what it does, the sentence it writes with default settings, its sockets and
  settings, and an example network to drop in (core/node_help.py, the same card agents read);
- the shot inset (Graph full view, bottom left): the display node's result, following the D flag.

Only painting and small widgets here; NodeView owns the state and MainWindow the commands.
"""

from __future__ import annotations

from PySide6.QtCore import QMimeData, QPointF, QRectF, Qt
from PySide6.QtGui import QDrag, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QLabel

from ..render import node_look as L

PARAM_MIME = "application/x-orrunfx-param"  # "node.param", dragged from the Lens onto a subnet to promote it
BAR_H = 34.0
PAD = 10.0
HELP_W = 380.0
INSET_W, INSET_H = 300.0, 190.0


def _glass(p: QPainter, r: QRectF, t: dict, alpha: float = 0.94) -> None:
    bg = L.colour(t, "nodecard.bottom")
    bg.setAlphaF(alpha)
    lay = L.Layout("mid", r.width(), r.height(), QRectF(), None)
    p.save()
    p.translate(r.topLeft())
    path = L.card_path(lay)
    p.fillPath(path, bg)
    p.setPen(QPen(L.colour(t, "nodecard.rim.lit"), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.restore()


def _button(p: QPainter, r: QRectF, text: str, t: dict, lit: bool = False) -> None:
    p.save()
    p.setPen(QPen(L.colour(t, "nodecard.flag.edge"), 1))
    p.setBrush(L.colour(t, "nodecard.flag.on" if lit else "nodecard.top"))
    p.drawRoundedRect(r, 3, 3)
    if lit:  # latched: the amber square (Gamma buttons)
        p.fillRect(QRectF(r.left() + 3, r.top() + 3, 6, 6), L.colour(t, "nodecard.flag.mark"))
    p.setFont(L.font(t, 13))
    p.setPen(L.colour(t, "nodecard.value"))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
    p.restore()


def button_width(text: str, t: dict) -> float:
    return QFontMetricsF(L.font(t, 13)).horizontalAdvance(text) + 22


def paint_path_bar(p: QPainter, at: QPointF, crumbs: list[dict], info: list[tuple[str, bool]],
                   buttons: list[tuple[str, str, bool]], t: dict, max_w: float) -> list[tuple[QRectF, tuple]]:
    """The path bar with its top left at ``at``. ``crumbs`` from nets.path (the last is where you are),
    ``info`` is text parts (live numbers True), ``buttons`` (key, text, latched). Returns the click targets:
    (rect, ("crumb", net id)) and (rect, ("button", key))."""
    cf, cb = L.font(t, 14), L.font(t, 14, bold=True)
    mono, word = L.font(t, 13, mono=True), L.font(t, 13)
    fm, fb, fmono, fword = QFontMetricsF(cf), QFontMetricsF(cb), QFontMetricsF(mono), QFontMetricsF(word)
    # widths first, so the glass fits what it holds
    parts: list[tuple] = []
    for i, c in enumerate(crumbs):
        last = i == len(crumbs) - 1
        label = c["label"] + (" (asset)" if c.get("asset") else "")
        parts.append(("crumb", c["id"], label, (fb if last else fm).horizontalAdvance(label), last))
        if not last:
            parts.append(("sep", None, "›", fm.horizontalAdvance(" › "), False))
    info_w = sum((fmono if live else fword).horizontalAdvance(text) for text, live in info)
    btn_w = sum(button_width(text, t) + 6 for _k, text, _l in buttons)
    w = PAD + sum(x[3] for x in parts) + (18 + info_w if info else 0) + (12 + btn_w if buttons else 0) + PAD
    w = min(w, max_w)
    box = QRectF(at.x(), at.y(), w, BAR_H)
    _glass(p, box, t)
    hits: list[tuple[QRectF, tuple]] = []
    x = box.left() + PAD
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    room = box.right() - PAD - (12 + btn_w if buttons else 0)
    for kind, key, text, width, last in parts:
        if x + width > room:
            break
        r = QRectF(x, box.top(), width, BAR_H)
        if kind == "sep":
            p.setFont(cf)
            p.setPen(L.colour(t, "nodecard.tertiary"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "›")
        else:
            p.setFont(cb if last else cf)
            p.setPen(L.colour(t, "nodecard.value" if last else "nodecard.key"))
            p.drawText(r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
            if not last:
                hits.append((r, ("crumb", key)))
        x += width
    if info:
        x += 18
        for text, live in info:
            f = mono if live else word
            wd = QFontMetricsF(f).horizontalAdvance(text)
            if x + wd > room:
                break
            p.setFont(f)
            p.setPen(L.colour(t, "nodecard.signal" if live else "nodecard.tertiary"))
            p.drawText(QRectF(x, box.top(), wd + 1, BAR_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
            x += wd
    bx = box.right() - PAD - btn_w + 6
    for key, text, lit in buttons:
        bw = button_width(text, t)
        r = QRectF(bx, box.top() + 5, bw, BAR_H - 10)
        _button(p, r, text, t, lit)
        hits.append((r, ("button", key)))
        bx += bw + 6
    p.restore()
    return hits


def _wrap(text: str, fm: QFontMetricsF, width: float, lines: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for word in text.split():
        nxt = f"{cur} {word}".strip()
        if fm.horizontalAdvance(nxt) <= width:
            cur = nxt
            continue
        out.append(cur)
        cur = word
        if len(out) == lines:
            break
    if len(out) < lines and cur:
        out.append(cur)
    if len(out) == lines and " ".join(out) != " ".join(text.split()):
        out[-1] = fm.elidedText(out[-1] + " …", Qt.TextElideMode.ElideRight, width)
    return out


def help_rows(c: dict, t: dict, inner: float) -> list[tuple]:
    """The help card as rows: ("text", line, colour key, font), ("head", text), ("sock", shape kind, name,
    type), ("row", key, value)."""
    body, story = L.font(t, 14), L.font(t, 14, bold=True)
    rows: list[tuple] = []
    for line in _wrap(c.get("help", ""), QFontMetricsF(body), inner, 6):
        rows.append(("text", line, "nodecard.key", body))
    if c.get("sentence"):
        rows.append(("head", "SAYS, WITH DEFAULT SETTINGS"))
        for line in _wrap(c["sentence"], QFontMetricsF(story), inner, 2):
            rows.append(("text", line, "nodecard.value", story))
    if c.get("inputs") or c.get("outputs"):
        rows.append(("head", "SOCKETS"))
        for s in c.get("inputs", []):
            rows.append(("sock", s["type"], f"in  {s['name']}" + ("  (many)" if s.get("many") else ""), s["type"]))
        for s in c.get("outputs", []):
            rows.append(("sock", s["type"], f"out  {s['name']}", s["type"]))
    params = c.get("params", [])
    if params:
        rows.append(("head", "SETTINGS"))
        for prm in params[:7]:
            v = prm["default"]
            if isinstance(v, list):
                v = ", ".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in v)
            elif isinstance(v, float):
                v = f"{v:g}"
            rows.append(("row", prm["label"], f"{v}{(' ' + prm['unit']) if prm.get('unit') else ''}" or "—"))
        if len(params) > 7:
            rows.append(("row", f"+{len(params) - 7} more in the Lens", ""))
    ex = c.get("example") or {}
    if ex.get("reads"):
        rows.append(("head", "EXAMPLE"))
        for line in _wrap(ex["reads"], QFontMetricsF(body), inner, 2):
            rows.append(("text", line, "nodecard.value", body))
    return rows


def paint_help_card(p: QPainter, at: QPointF, c: dict, t: dict, bounds: QRectF) -> list[tuple[QRectF, tuple]]:
    """The help card with its top left at ``at`` (kept inside ``bounds``). Returns its click targets."""
    inner = HELP_W - 24
    rows = help_rows(c, t, inner)
    lh = QFontMetricsF(L.font(t, 14)).height() + 4
    h = 12 + 28 + sum(lh + (6 if r[0] == "head" else 0) for r in rows) + 12 + 30 + 10
    if h > bounds.height() - 8:  # a short view: fewer settings, never cut text
        while h > bounds.height() - 8 and any(r[0] == "row" for r in rows):
            i = max(i for i, r in enumerate(rows) if r[0] == "row")
            rows.pop(i)
            h -= lh
    box = QRectF(at.x(), at.y(), HELP_W, h)
    box.moveLeft(max(bounds.left() + 4, min(box.left(), bounds.right() - box.width() - 4)))
    box.moveTop(max(bounds.top() + 4, min(box.top(), bounds.bottom() - box.height() - 4)))
    _glass(p, box, t, 1.0)
    node = {"type": c["type"], "kind": {"source": "object"}.get(c["category"], c["category"])}
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(box.topLeft())
    L.paint_icon(p, L.icon_name(node), QPointF(12, 12), L.colour(t, f"family.{L.family(node)}"))
    p.setFont(L.font(t, 16, bold=True))
    p.setPen(L.colour(t, "nodecard.value"))
    p.drawText(QRectF(36, 8, inner - 120, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, c["label"])
    p.setFont(L.font(t, 12))
    p.setPen(L.colour(t, "nodecard.tertiary"))
    p.drawText(QRectF(12, 8, inner, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"HELP · F1 · v{c.get('version', 1)}")
    y = 12 + 28
    head = L.font(t, 12)
    head.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 114)
    for r in rows:
        if r[0] == "head":
            y += 6
            p.setFont(head)
            p.setPen(L.colour(t, "nodecard.tertiary"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r[1])
        elif r[0] == "text":
            p.setFont(r[3])
            p.setPen(L.colour(t, r[2]))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r[1])
        elif r[0] == "sock":
            L.paint_socket(p, r[1], QPointF(18, y + lh / 2), t)
            p.setFont(L.font(t, 13))
            p.setPen(L.colour(t, "nodecard.key"))
            p.drawText(QRectF(32, y, inner - 20, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r[2])
            p.setPen(L.colour(t, "nodecard.tertiary"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, r[3])
        else:
            p.setFont(L.font(t, 13))
            p.setPen(L.colour(t, "nodecard.key"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r[1])
            p.setFont(L.font(t, 13, mono=True))
            p.setPen(L.colour(t, "nodecard.value"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       QFontMetricsF(L.font(t, 13, mono=True)).elidedText(r[2], Qt.TextElideMode.ElideRight, inner * 0.55))
        y += lh
    y += 12
    hits = []
    bw = button_width("Add example", t)
    r = QRectF(12, y, bw, 28)
    _button(p, r, "Add example", t)
    hits.append((r.translated(box.topLeft()), ("button", "example")))
    p.setFont(L.font(t, 12))
    p.setPen(L.colour(t, "nodecard.tertiary"))
    p.drawText(QRectF(12, y, inner, 28), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, "Esc or F1 closes")
    p.restore()
    hits.append((box, ("card", None)))
    return hits


def paint_inset(p: QPainter, r: QRectF, title: str, img, t: dict, note: str = "") -> None:
    """The shot inset: the display node's result, with what it follows written on top."""
    _glass(p, r, t, 0.96)
    p.save()
    p.setFont(L.font(t, 13))
    p.setPen(L.colour(t, "nodecard.key"))
    head = QRectF(r.left() + 10, r.top() + 4, r.width() - 20, 22)
    p.drawText(head, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "View")
    p.setPen(L.colour(t, "nodecard.tertiary"))
    p.drawText(head, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
               QFontMetricsF(p.font()).elidedText(f"follows D · {title}" if title else "no display flag",
                                                  Qt.TextElideMode.ElideRight, r.width() - 70))
    pic = QRectF(r.left() + 8, r.top() + 28, r.width() - 16, r.height() - 36)
    p.fillRect(pic, L.colour(t, "nodecard.preview"))
    if img is not None and not img.isNull():
        s = min(pic.width() / img.width(), pic.height() / img.height()) * img.devicePixelRatio()
        w, h = img.width() / img.devicePixelRatio() * s, img.height() / img.devicePixelRatio() * s
        p.drawImage(QRectF(pic.center().x() - w / 2, pic.center().y() - h / 2, w, h), img)
    else:
        p.setFont(L.font(t, 13))
        p.setPen(L.colour(t, "nodecard.tertiary"))
        p.drawText(pic.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                   note or "Press R on a node to show its result here")
    p.restore()


class ParamLabel(QLabel):
    """A Lens label you can drag onto a subnet (or its name in the path bar) to promote that setting."""

    def __init__(self, text: str, target: str):
        super().__init__(text)
        self.target = target  # "node.param"
        self._at = None
        self.setToolTip(self.toolTip())

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._at = e.position()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._at is not None and (e.position() - self._at).manhattanLength() > 6:
            self._at = None
            drag = QDrag(self)
            md = QMimeData()
            md.setData(PARAM_MIME, self.target.encode())
            md.setText(self.target)
            drag.setMimeData(md)
            drag.exec(Qt.DropAction.CopyAction)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self._at = None
        super().mouseReleaseEvent(e)
