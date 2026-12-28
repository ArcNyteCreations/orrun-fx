"""Split areas on screen (docs/UI_DESIGN.md "Split areas"): the room between the two Ls cut into views and editors, each with its
own header, the borders between them to drag, and a corner on each to drag for a split or a join. ``app/areas.py`` holds the
layout; an editor is the Stage's own drawer, laid in its area."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QActionGroup, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QWidget
from shiboken6 import isValid

from ..areas import GAP, SIDES, VIEW, Areas, Rect
from ..icons import icon
from ..theme import TOKENS
from .components import MIN_TARGET
from .paint import colour
from .hud import AxisBall, HudButton, HudRow

EDGE = 4  # px between the areas and the Ls round them
CORNER = 18  # px of the corner handle
PULL = 14  # px a corner is dragged before it does something
VIEW_WORD, VIEW_ICON = "3D View", "view3d"
QUICK = (("wire", "shading_wire", "Wireframe"), ("solid", "shading_solid", "Solid"), ("lit", "shading_rendered", "Lit"),
         ("rendered", "render_still", "Rendered"))


def kind_word(kind: str) -> str:
    from .window import panel_word

    return VIEW_WORD if kind == VIEW else panel_word(kind)


def kind_icon(kind: str) -> str:
    from .window import ARM_ICONS

    return VIEW_ICON if kind == VIEW else ARM_ICONS[kind][0] if kind in ARM_ICONS else {"Curves": "sharpcurve"}.get(kind, "grid")


def kind_button(kind: str) -> HudButton:
    b = HudButton("", "What this area shows. Its menu also splits and closes the area", kind_icon(kind), arrow=True)
    b.setAccessibleName("Editor Type")
    b.setObjectName("areaKind")
    return b


class ViewHead(QObject):
    """The light header of a view beside the main one: what the area shows, which view it is, how it is shaded, its axis ball."""

    def __init__(self, chrome: AreaChrome, id_: int):
        super().__init__(chrome)
        host = chrome.host
        self.id = id_
        self.left, self.right, self.ball = HudRow(host, "areaHeadLeft"), HudRow(host, "areaHeadRight"), AxisBall(host)
        self.kind = kind_button(VIEW)
        self.kind.clicked.connect(lambda: chrome.kind_menu(id_).popup(_under(self.kind)))
        self.name = HudButton("Perspective", "Which way this view looks, or through which camera", arrow=True)
        self.name.setObjectName("areaView")
        self.name.clicked.connect(lambda: chrome.view_menu(id_).popup(_under(self.name)))
        self.left.add(self.kind)
        self.left.add(self.name)
        self.shades: dict[str, HudButton] = {}
        for key, glyph, word in QUICK:
            b = HudButton("", f"{word} in this view", glyph, checkable=True)
            b.setAccessibleName(f"{word} in this view")
            b.clicked.connect(lambda _=False, k=key: chrome.shade(id_, k))
            self.right.add(b)
            self.shades[key] = b
        self.ball.set_size(76)
        self.ball.on_axis = lambda axis, sign: chrome.steer(id_, lambda: chrome.on_axis(axis, sign))
        self.ball.on_orbit = lambda dx, dy: chrome.steer(id_, lambda: chrome.host.nav_drag("orbit", dx, dy))
        self.parts = (self.left, self.right, self.ball)
        for w in (*self.parts, *self.shades.values(), self.kind, self.name):
            w.installEventFilter(chrome)
            w.setProperty("area", id_)

    def place(self, r: QRect, nav: bool) -> None:
        for row in (self.left, self.right):
            row.lay.invalidate()
            row.resize(row.lay.sizeHint().width(), MIN_TARGET)
        self.left.move(r.left() + 6, r.top() + 3)
        self.right.move(r.right() - self.right.width() - 4, r.top() + 3)
        self.left.show()
        self.right.setVisible(self.right.x() > self.left.geometry().right() + 4)
        self.ball.move(r.right() - self.ball.width() - 6, r.top() + MIN_TARGET + 6)
        self.ball.setVisible(nav and r.width() > 260 and r.height() > 190)

    def drop(self) -> None:
        for w in self.parts:
            w.hide()
            w.deleteLater()
        self.deleteLater()


def _under(b: QWidget) -> QPoint:
    return b.mapToGlobal(b.rect().bottomLeft())


class AreaGrip(QWidget):
    """The border between two areas: drag to resize, double-click for even halves, right-click for its menu."""

    def __init__(self, chrome: AreaChrome, path: str):
        super().__init__(chrome.host)
        self.setObjectName("areaGrip")
        self.chrome, self.path, self.way = chrome, path, "x"
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setToolTip("Drag to resize; right-click to split, join or swap")
        self._down = self._moved = False

    def set_way(self, way: str) -> None:
        self.way = way
        self.setCursor(Qt.CursorShape.SplitHCursor if way == "x" else Qt.CursorShape.SplitVCursor)

    def _at(self, e) -> QPointF:
        return QPointF(self.pos()) + e.position()

    def mousePressEvent(self, e) -> None:
        self._down, self._moved = e.button() == Qt.MouseButton.LeftButton, False
        if e.button() == Qt.MouseButton.RightButton:
            self.chrome.border_menu(self.path, self._at(e)).popup(e.globalPosition().toPoint())
        e.accept()

    def mouseMoveEvent(self, e) -> None:
        if self._down:
            self._moved = True
            at = self._at(e)
            self.chrome.resize(self.path, (at.x() if self.way == "x" else at.y()) - GAP / 2)

    def mouseReleaseEvent(self, _e) -> None:
        if self._down and self._moved:
            self.chrome.changed()
        self._down = False

    def mouseDoubleClickEvent(self, _e) -> None:
        self.chrome.even(self.path)


class AreaCorner(QWidget):
    """An area's lower corner: drag into the area to split it there, out over a neighbour to join it."""

    def __init__(self, chrome: AreaChrome, id_: int, right: bool):
        super().__init__(chrome.host)
        self.setObjectName("areaCorner")
        self.chrome, self.id, self.right = chrome, id_, right
        self.setFixedSize(CORNER, CORNER)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("Drag into this area to split it, or over the one beside it to join them")
        self._from: QPointF | None = None
        self.plan: tuple | None = None

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = colour(str(TOKENS["text"]))
        c.setAlphaF(0.95 if self.underMouse() or self._from is not None else 0.4)
        s = CORNER
        for ink, width in ((colour("#000000"), 3.0), (c, 1.4)):
            if width > 2:
                ink.setAlphaF(0.35)
            p.setPen(QPen(ink, width))
            for d in (5, 10):
                p.drawLine(QPointF(s - 3 - d, s - 3) if self.right else QPointF(3 + d, s - 3),
                           QPointF(s - 3, s - 3 - d) if self.right else QPointF(3, s - 3 - d))
        p.end()

    def enterEvent(self, _e) -> None:
        self.update()

    def leaveEvent(self, _e) -> None:
        self.update()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self._from = QPointF(self.pos()) + e.position()
        elif self._from is not None:  # the other button calls it off
            self._end()
        e.accept()

    def mouseMoveEvent(self, e) -> None:
        if self._from is not None:
            self.plan = self.chrome.corner_plan(self.id, self._from, QPointF(self.pos()) + e.position(), self.right)
            self.chrome.show_plan(self.plan)

    def _end(self) -> tuple | None:
        plan, self.plan, self._from = self.plan, None, None
        self.chrome.show_plan(None)
        self.update()
        return plan

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self._from is not None:
            plan = self._end()
            if plan is not None:
                self.chrome.do_plan(plan)


class AreaLines(QWidget):
    """The areas' outlines (the live view's is lighter), and what a corner being dragged would do."""

    def __init__(self, chrome: AreaChrome):
        super().__init__(chrome.host)
        self.setObjectName("areaLines")
        self.chrome = chrome
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.plan: tuple | None = None
        self.hide()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        off = QPointF(self.pos())
        rects = self.chrome.shown()
        live = self.chrome.host.view_now.id
        kinds = {n.id: n.kind for n in self.chrome.areas.leaves()}
        if len(rects) > 1:
            for i, r in rects.items():
                if kinds.get(i) == VIEW:
                    p.setPen(QPen(colour(str(TOKENS["text.dim" if i == live else "border.strong"])), 1))
                    p.drawRect(QRectF(*r).translated(-off).adjusted(0.5, 0.5, -0.5, -0.5))
        if self.plan is not None:
            what, *rest = self.plan
            ink = colour(str(TOKENS["focus.ring"]))
            p.setPen(QPen(ink, 2))
            if what == "split":
                i, way, share, _before = rest
                x, y, w, h = self.chrome.areas.rects(self.chrome.room())[i]
                at = QPointF(x + w * share, y) if way == "x" else QPointF(x, y + h * share)
                p.drawLine(at - off, at - off + (QPointF(0, h) if way == "x" else QPointF(w, 0)))
            else:
                _keep, gone, side = rest
                r = QRectF(*self.chrome.areas.rects(self.chrome.room())[gone]).translated(-off)
                shade = colour("#000000")
                shade.setAlphaF(0.55)
                p.fillRect(r, shade)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(ink)
                c, k = r.center(), 22.0
                d = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[side]
                n = (-d[1], d[0])
                p.drawPolygon(QPolygonF([c + QPointF(d[0] * k, d[1] * k), c + QPointF(n[0] * k, n[1] * k), c - QPointF(n[0] * k, n[1] * k)]))
        p.end()


class AreaChrome(QObject):
    """The areas inside the Ls. The Stage asks it where editors go and the viewport is told which views to draw."""

    def __init__(self, stage: Any, host: Any):
        super().__init__(stage)
        self.stage, self.host = stage, host
        self.areas = Areas()
        self.full: int | None = None  # the area that fills the room
        self.heads: dict[int, ViewHead] = {}
        self.grips: dict[str, AreaGrip] = {}
        self.corners: dict[int, tuple[AreaCorner, AreaCorner]] = {}
        self.lines = AreaLines(self)
        self.on_change: Callable[[], None] | None = None  # the person changed the layout
        self.on_born: Callable[[list[int]], None] | None = None  # new views were made
        self.on_shade: Callable[[str], None] | None = None  # the live view's shading was picked
        self.on_axis: Callable[[str, int], None] = lambda _axis, _sign: None  # look along an axis, in the live view
        self.on_apply: Callable[[], None] | None = None  # the same areas, shown another way
        self.look_for: Callable[[Any], dict] = lambda leaf: leaf.look  # how a new view starts
        self.fill_view: Callable[[QMenu, int], None] | None = None  # the menu of a view's name
        self.kinds: Callable[[], list[str]] = lambda: []  # the editors there are now
        self.notice: Callable[[str], None] = lambda _t: None
        self.menu: QMenu | None = None

    # -- where things are --------------------------------------------------------------------------------------------
    def room(self) -> Rect:
        """What the Ls, an open bottom panel and a pinned frame leave."""
        s = self.stage
        left, top = s.leg_x() - 4, s.hud_y() - 2
        right = s.shot_rect().right() + 1 - EDGE
        floor = (s.low_rect().top() if s._low_open() else s.shot_rect().bottom() + 1 if s._pinned_low() else s.strip_y()) - EDGE
        return (left, top, max(120, right - left), max(90, floor - top))

    def whole(self) -> bool:
        """One view and nothing else: it fills the window under the Ls."""
        return self.areas.single()

    def shown(self) -> dict[int, Rect]:
        """{area: its place} of what is on screen."""
        room = self.room()
        if self.full is not None and self.areas.leaf(self.full) is not None:
            return {self.full: room}
        return self.areas.rects(room)

    def names(self) -> set[str]:
        """The editors that are in areas, seen or not."""
        return set(self.areas.editors())

    def editor_rects(self) -> dict[str, QRect]:
        if self.whole():
            return {}
        rects = self.shown()
        return {n.kind: QRect(*rects[n.id]) for n in self.areas.leaves() if n.kind != VIEW and n.id in rects}

    def main(self) -> int | None:
        """The view that wears the full header: the first one on screen."""
        rects = self.shown()
        return next((n.id for n in self.areas.views() if n.id in rects), None)

    def main_rect(self) -> QRect | None:
        """Its place; None while it fills the window, an empty rect while no view is on screen."""
        if self.whole():
            return None
        i = self.main()
        return QRect() if i is None else QRect(*self.shown()[i])

    def under(self, pos) -> int | None:
        return next((i for i, (x, y, w, h) in self.shown().items() if x <= pos.x() < x + w and y <= pos.y() < y + h), None)

    # -- placing -------------------------------------------------------------------------------------------------------
    def tell_views(self, _opening: bool = False) -> None:
        """Hand the viewport its views."""
        rects, views = self.shown(), self.areas.views()
        if self.whole():
            new = self.host.set_views([(views[0].id, None, {})])
        else:
            on = [n for n in views if n.id in rects]
            if on:
                spots = [(n.id, rects[n.id]) for n in on]
            else:  # an editor fills the room: the view behind it draws next to nothing
                x, y, w, h = self.room()
                on, spots = views[:1], [(views[0].id, (x + w // 2, y + h // 2, 16, 16))]
            ids = {n.id for n in on}
            new = self.host.set_views([(i, r, self.look_for(self.areas.leaf(i)) if self.host.view(i) is None else {}) for i, r in spots],
                                      tuple(n.id for n in views if n.id not in ids))
        if new and self.on_born is not None:
            self.on_born(new)

    def place(self) -> None:
        rects = self.shown()
        main, room = self.main(), self.room()
        others = [n.id for n in self.areas.views() if n.id in rects and n.id != main] if not self.whole() else []
        for i in [i for i in self.heads if i not in others]:
            self.heads.pop(i).drop()
        for i in others:
            if i not in self.heads:
                self.heads[i] = ViewHead(self, i)
            self.heads[i].place(QRect(*rects[i]), self.stage.show_nav)
        borders = {} if self.whole() or self.full is not None else self.areas.borders(room)
        for path in [q for q in self.grips if q not in borders]:
            g = self.grips.pop(path)
            g.hide()
            g.deleteLater()
        for path, (way, (x, y, w, h)) in borders.items():
            if path not in self.grips:
                self.grips[path] = AreaGrip(self, path)
            g = self.grips[path]
            g.set_way(way)
            g.setGeometry(QRect(x - 2, y, w + 4, h) if way == "x" else QRect(x, y - 2, w, h + 4))
            g.show()
        want = [] if self.full is not None or self.stage.full else list(rects)
        for i in [i for i in self.corners if i not in want]:
            for c in self.corners.pop(i):
                c.hide()
                c.deleteLater()
        for i in want:
            if i not in self.corners:
                self.corners[i] = (AreaCorner(self, i, False), AreaCorner(self, i, True))
            x, y, w, h = rects[i]
            for c in self.corners[i]:
                c.move(x + w - CORNER if c.right else x, y + h - CORNER)
                c.show()
        self.lines.setGeometry(QRect(*room))
        self.lines.setVisible(not self.whole() and self.full is None or self.lines.plan is not None)
        self.lines.update()

    def raise_(self) -> None:
        self.lines.raise_()
        for h in self.heads.values():
            for w in h.parts:
                w.raise_()

    def raise_handles(self) -> None:
        """Over the editors."""
        for g in self.grips.values():
            g.raise_()
        for pair in self.corners.values():
            for c in pair:
                c.raise_()

    def sync(self, words: Callable[[int], str]) -> None:
        """The light headers say what their views show: called as the views are drawn and on every status tick."""
        for i, h in self.heads.items():
            v = self.host.view(i)
            if v is None:
                continue
            with self.host.as_pane(v):
                shading, basis, word = self.host.shading, self.host.camera.basis(), words(i)
            h.ball.set_basis(*basis)
            offered = {k for k, *_ in self.modes()}
            for k, b in h.shades.items():
                b.setVisible(k in offered)
                b.setChecked(k == shading)
            if h.name.text() != word:
                h.name.setText(word)
                h.left.resize(h.left.lay.sizeHint().width(), MIN_TARGET)
                r = self.shown().get(i)
                if r is not None:
                    h.place(QRect(*r), self.stage.show_nav)

    modes: Callable[[], tuple] = staticmethod(lambda: ())  # the shadings on offer

    def eventFilter(self, w, e) -> bool:
        """The mouse on a view's own controls makes it the live view, as the mouse in the view does."""
        if e.type() in (QEvent.Type.Enter, QEvent.Type.MouseButtonPress):
            i = w.property("area")
            i = self.main() if i is None else i
            if i is not None:
                self.host.activate(i)
        return False

    # -- changing --------------------------------------------------------------------------------------------------------
    def changed(self) -> None:
        if self.on_change is not None:
            self.on_change()
        else:
            self.stage.place()

    def resize(self, path: str, at: float) -> None:
        if self.areas.resize(path, self.room(), at):
            self.stage.place()

    def even(self, path: str) -> None:
        n: Any = self.areas.root
        for step in path:
            n = getattr(n, step)
        n.share = 0.5
        self.changed()

    def split(self, i: int, way: str, share: float = 0.5, before: bool = False, kind: str | None = None) -> int | None:
        if not self.areas.fits(i, way, self.room()):
            self.notice("This area is too small to split")
            return None
        self.full = None
        if self.whole():
            self.host.set_view_lift((0, 0))  # its camera without what the lift for the Ls adds
        self.keep_looks()
        new = self.areas.split(i, way, share, kind, before)
        if new is None:
            return None
        self.changed()
        return new.id

    def close(self, i: int) -> bool:
        self.keep_looks()
        ok = self.areas.close(i)
        if ok:
            self.full = None
            self.changed()
        return ok

    def join(self, keep: int, gone: int) -> bool:
        self.keep_looks()
        n = self.areas.leaf(gone)
        if n is not None and n.kind == VIEW and len(self.areas.views()) == 1:
            self.notice("The last view stays: put the other area away instead")
            return False
        ok = self.areas.join(keep, gone)
        if ok:
            self.changed()
        return ok

    def swap(self, i: int, j: int) -> bool:
        ok = self.areas.swap(i, j)
        if ok:
            self.changed()
        return ok

    def show(self, i: int, kind: str) -> bool:
        self.keep_looks()
        n = self.areas.leaf(i)
        if n is not None and n.kind == VIEW and kind != VIEW and len(self.areas.views()) == 1 and self.areas.showing(kind) is None:
            # the only view: the editor opens beside it instead
            return self.split(i, "x", 0.6, kind=kind) is not None
        ok = self.areas.show(i, kind)
        if ok:
            if self.full == i and kind != VIEW and (there := self.areas.showing(kind)) is not None:
                self.full = there.id  # the two changed places: what was picked is what fills the room
            self.changed()
        return ok

    def fill(self, i: int | None) -> None:
        """One area takes the room, or (None) all are back."""
        self.full = i if i is not None and self.full != i and not self.whole() else None
        self.on_apply() if self.on_apply is not None else self.stage.place()

    def shade(self, i: int, key: str) -> None:
        self.host.activate(i)
        if self.on_shade is not None:
            self.on_shade(key)

    def steer(self, i: int, do: Callable[[], None]) -> None:
        """Something done to view ``i``."""
        self.host.activate(i)
        do()

    def keep_looks(self) -> None:
        """Note where each view looks from, so a copy or a workspace that comes back has it."""
        there = {v.id: v for v in (*self.host.view_list, *self.host.views_away)}
        for n in self.areas.views():
            v = there.get(n.id)
            if v is not None:
                n.look = {**({"start": n.look["start"]} if "start" in n.look else {}), **self.host.look_of(v)}

    # -- a corner being dragged ------------------------------------------------------------------------------------------
    def corner_plan(self, i: int, a: QPointF, b: QPointF, right: bool) -> tuple | None:
        """What letting go at ``b`` would do: ("split", area, way, share, before) or ("join", keep, gone, side)."""
        dx, dy = b.x() - a.x(), b.y() - a.y()
        if max(abs(dx), abs(dy)) < PULL:
            return None
        rects = self.areas.rects(self.room())
        x, y, w, h = rects[i]
        if x <= b.x() < x + w and y <= b.y() < y + h:
            way = "x" if abs(dx) >= abs(dy) else "y"
            if not self.areas.fits(i, way, self.room()):
                return None
            share = (b.x() - x) / w if way == "x" else (b.y() - y) / h
            return ("split", i, way, min(max(share, 0.05), 0.95), way == "x" and not right)
        there = next((j for j, r in rects.items() if QRectF(*r).contains(b)), None)
        if there is None or not self.areas.can_close(there):
            return None
        side = next((s for s in SIDES if self.areas.beside(i, s) == there), None)
        return None if side is None else ("join", i, there, side)

    def show_plan(self, plan: tuple | None) -> None:
        self.lines.plan = plan
        self.lines.setGeometry(QRect(*self.room()))
        self.lines.setVisible(plan is not None or not self.whole())
        if plan is not None:
            self.lines.raise_()
        self.lines.update()
        if plan is None:
            self.stage.place()

    def do_plan(self, plan: tuple) -> None:
        if plan[0] == "split":
            _w, i, way, share, before = plan
            self.split(i, way, share, before)
        else:
            self.join(plan[1], plan[2])

    # -- menus ------------------------------------------------------------------------------------------------------------
    def _menu(self, name: str) -> QMenu:
        if self.menu is not None and isValid(self.menu):
            self.menu.deleteLater()
        self.menu = m = QMenu(self.host)
        m.setObjectName(name)
        m.setToolTipsVisible(True)
        return m

    def kind_menu(self, i: int) -> QMenu:
        """What an area shows, and what can be done with it."""
        m = self._menu("areaKindMenu")
        n = self.areas.leaf(i)
        if n is None:
            return m
        group = QActionGroup(m)
        for kind in (VIEW, *self.kinds()):
            a = m.addAction(kind_word(kind), lambda k=kind: self.show(i, k))
            a.setCheckable(True)
            a.setChecked(kind == n.kind)
            group.addAction(a)
        m.addSeparator()
        room = self.room()
        for way, word, glyph in (("x", "Split Left and Right", "split_vertical"), ("y", "Split Top and Bottom", "split_horizontal")):
            a = m.addAction(icon(glyph), word, lambda w=way: self.split(i, w))
            a.setEnabled(self.areas.fits(i, way, room))
        a = m.addAction(icon("fullscreen_exit" if self.full else "fullscreen_enter"), "Back to All Areas" if self.full else "Maximize Area",
                        lambda: self.fill(None if self.full else i))
        a.setEnabled(not self.whole())
        a = m.addAction(icon("x"), "Close Area", lambda: self.close(i))
        a.setEnabled(self.areas.can_close(i))
        return m

    def view_menu(self, i: int) -> QMenu:
        m = self._menu("areaViewMenu")
        self.host.activate(i)
        if self.fill_view is not None:
            self.fill_view(m, i)
        return m

    def border_menu(self, path: str, at: QPointF) -> QMenu:
        """Blender's area options on the border: split either side, join, swap."""
        m = self._menu("areaBorderMenu")
        way, _r = self.areas.borders(self.room())[path]
        step = QPointF(GAP + 4, 0) if way == "x" else QPointF(0, GAP + 4)
        a, b = self.under(at - step), self.under(at + step)
        if a is None or b is None:
            return m
        kinds = {n.id: kind_word(n.kind) for n in self.areas.leaves()}
        names = ("Left", "Right") if way == "x" else ("Top", "Bottom")
        room = self.room()
        for i, side in ((a, names[0]), (b, names[1])):
            for w, word, glyph in (("x", "Left and Right", "split_vertical"), ("y", "Top and Bottom", "split_horizontal")):
                act = m.addAction(icon(glyph), f"Split {side} Area {word}", lambda i=i, w=w: self.split(i, w))
                act.setEnabled(self.areas.fits(i, w, room))
        m.addSeparator()
        near = any(self.areas.beside(a, s) == b for s in SIDES)
        for keep, gone, side in ((a, b, names[0]), (b, a, names[1])):
            act = m.addAction(f"Join: Keep {side} ({kinds[keep]})", lambda k=keep, g=gone: self.join(k, g))
            act.setEnabled(near and self.areas.can_close(gone))
        m.addSeparator()
        m.addAction("Swap Areas", lambda: self.swap(a, b))
        return m


__all__ = ["AreaChrome", "AreaCorner", "AreaGrip", "ViewHead", "kind_button", "kind_icon", "kind_word"]
