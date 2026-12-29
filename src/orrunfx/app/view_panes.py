"""Several views in one viewport (docs/UI_DESIGN.md "Split areas").

The viewport draws every view into one frame. The view under the mouse is the live one: ``camera``, ``shading`` and the rest
of ``LIVE`` on the viewport are that view's, so a tool, a key or a menu works in it without knowing there are others.
Another view's values wait on its ``ViewPane``; ``as_pane`` puts them in place while it is drawn.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt

LIVE = ("camera", "free_camera", "through", "_locked", "shading", "_rendered")  # what each view has of its own
HEAD = 40  # px at a view's top that its header takes
NO_BUTTON = Qt.MouseButton.NoButton


class ViewPane:
    def __init__(self, id_: int, rect: tuple[int, int, int, int] | None = None):
        self.id = id_
        self.rect = rect  # (x, y, width, height) in the viewport; None: all of it
        self.camera: Any = None
        self.free_camera: Any = None
        self.through: str | None = None  # the camera it looks through (app/camera_view.py)
        self._locked: Any = None
        self.shading = "lit"
        self._rendered: Any = None
        self.wants = ""  # "shot": goes to the shot's camera as soon as there is one


class _Follow(QObject):
    """Makes the view under the mouse the live one, before any tool hears of the event."""

    ON = {QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel,
          QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop}  # fmt: skip

    def eventFilter(self, view, e) -> bool:
        t = e.type()
        if t not in self.ON or len(view.view_list) < 2:
            return False
        held = e.buttons()
        if t in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            held &= ~e.button()
        if t in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop) or held == NO_BUTTON:
            view.follow(e.position())
        return False


class ViewPanes:
    """Mixed into both viewports."""

    if TYPE_CHECKING:
        camera: Any
        free_camera: Any
        shading: str
        width: Any
        height: Any
        update: Any
        settle: Any
        _handle_drag: Any
        _tool_drag: Any
        _groom_adjust: Any
        scene_bounds: Any
        looking_through: Any
        _fit_room: Any

    def _init_panes(self) -> None:
        self.through: str | None = None
        self._locked: Any = None  # the orbit camera a locked move works on
        self._rendered: Any = None  # Rendered's own state (the Vulkan view)
        self.view_now = ViewPane(1)
        self.view_list = [self.view_now]  # the views drawn, the main one first
        self.views_away: list[ViewPane] = []
        self.pane_locked: Callable[[], bool] = lambda: False  # set by the window: a tool holds the mouse in this view
        self.on_view_changed: Callable[[], None] | None = None  # another view is the live one
        self._guest = False  # a view that is not the live one is being drawn
        self._follow = _Follow(cast(QObject, self))
        self.installEventFilter(self._follow)

    def installEventFilter(self, f) -> None:  # noqa: N802
        """Every tool listens in on the view; the view under the mouse is picked before any of them (Qt asks the filter
        put in last first)."""
        w = cast(Any, super())
        w.installEventFilter(f)
        mine = getattr(self, "_follow", None)
        if mine is not None and f is not mine:
            w.installEventFilter(mine)

    # -- which view ----------------------------------------------------------------------------------------------
    def view(self, id_: int) -> ViewPane | None:
        return next((v for v in self.view_list if v.id == id_), None)

    def view_under(self, pos) -> ViewPane | None:
        for v in self.view_list:
            if v.rect is None or v.rect[0] <= pos.x() < v.rect[0] + v.rect[2] and v.rect[1] <= pos.y() < v.rect[1] + v.rect[3]:
                return v
        return None

    def follow(self, pos: QPointF) -> None:
        if self._handle_drag is not None or self._tool_drag is not None or self._groom_adjust is not None or self.pane_locked():
            return
        v = self.view_under(pos)
        if v is not None:
            self.activate(v.id)

    def _put(self, v: ViewPane) -> None:
        for k in LIVE:
            setattr(self.view_now, k, getattr(self, k))
        for k in LIVE:
            setattr(self, k, getattr(v, k))
        self.view_now = v

    def activate(self, id_: int) -> bool:
        """Make a view the live one."""
        v = self.view(id_)
        if v is None or v is self.view_now:
            return False
        self.settle()
        self._put(v)
        if self.on_view_changed is not None:
            self.on_view_changed()
        self.update()
        return True

    @contextmanager
    def as_pane(self, v: ViewPane) -> Generator[None]:
        """Inside, the viewport is view ``v``: to draw it, or to bring it up to date."""
        was, guest = self.view_now, self._guest
        if v is was:
            yield
            return
        self._put(v)
        self._guest = True
        try:
            yield
        finally:
            self._put(was)
            self._guest = guest

    def each_view(self) -> Iterator[ViewPane]:
        """Every view in turn, in place while the loop is at it; the live one last."""
        for v in sorted(self.view_list, key=lambda v: v is self.view_now):
            with self.as_pane(v):
                yield v

    def frame_others(self) -> None:
        """Fit everything in each view but the live one, at once: the side views stood where the last scene was, so what came after a
        landscape was a speck in them (testers, round ten)."""
        box = self.scene_bounds()
        if box is None:
            return
        now = self.view_now
        for v in self.each_view():
            if v is not now and not self.looking_through() and self.camera.frame(*box):
                self._fit_room()

    # -- where the live view is ----------------------------------------------------------------------------------
    def whole(self) -> bool:
        """The live view fills the window, under the Ls."""
        return self.view_now.rect is None

    def view_rect(self) -> tuple[int, int, int, int]:
        return self.view_now.rect or (0, 0, max(1, self.width()), max(1, self.height()))

    def view_height(self) -> int:
        return self.view_rect()[3]

    def view_middle(self) -> QPointF:
        x, y, w, h = self.view_rect()
        return QPointF(x + w / 2, y + h / 2)

    def low_corner(self) -> QPointF:
        """Where a line of text at the view's foot starts."""
        x, y, _w, h = self.view_rect()
        return QPointF(x + 12, y + h - 40)

    def in_view(self, pos) -> bool:
        x, y, w, h = self.view_rect()
        return x <= pos.x() < x + w and y <= pos.y() < y + h

    def project(self, pts):
        """World points -> (places in the viewport (N, 2), view depths (N,)) through the live view."""
        x, y, w, h = self.view_rect()
        xy, z = self.camera.project(np.asarray(pts, float).reshape(-1, 3), w, h)
        return np.asarray(xy, float) + (x, y), z

    def paint_views(self, p, paint: Callable) -> None:
        """Draw something 2D over every view, each kept inside the part of its area that nothing covers."""
        for v in self.each_view():
            p.save()
            p.setClipRect(self.clear_rect())  # never over the bars and the sidebar
            paint()
            p.restore()

    covered: Callable | None = None  # the window's: the QRect that its bars and sidebar leave open

    under_header: Callable | None = None  # the window's: how far down the view's own header goes

    def clear_rect(self) -> QRectF:
        """The part of the view that nothing covers."""
        r = QRectF(*self.view_rect())
        return r if self.covered is None else r.intersected(QRectF(self.covered()))

    def below_header(self) -> QRectF:
        """The part of the view under its own row of buttons, where a mode may write."""
        r = self.clear_rect()
        if self.under_header is not None and self.covered is not None:
            r.setTop(min(r.bottom(), r.top() + max(0.0, self.under_header() - QRectF(self.covered()).top())))
        return r

    def mode_frame(self, p) -> None:
        """The rule a mode draws round the view it works in, with the pen that is set."""
        if not self._guest:
            p.drawRect(self.clear_rect().adjusted(1, 1, -1, -1))

    # -- which views there are -----------------------------------------------------------------------------------
    def look_of(self, v: ViewPane) -> dict:
        """A view's place and shading as plain values, to save."""
        with self.as_pane(v):
            c = self.free_camera if hasattr(self.camera, "pose") else self.camera
            return {"target": [round(float(x), 5) for x in c.target], "distance": float(c.distance), "yaw": float(c.yaw),
                    "pitch": float(c.pitch), "ortho": bool(c.ortho), "axis": bool(c.on_axis), "shading": self.shading, "through": self.through}

    def _born(self, id_: int, rect, look: dict) -> ViewPane:
        """A new view: a copy of the live one, or as ``look`` says."""
        v = ViewPane(id_, rect)
        cam = self.free_camera if hasattr(self.camera, "pose") else self.camera
        v.camera = v.free_camera = copy.deepcopy(cam)
        v.shading, v.through = self.shading, self.through
        if look:
            try:
                c = v.camera
                if "target" in look:
                    t = np.array([float(x) for x in look["target"]])
                    d = float(look["distance"])
                    if t.shape == (3,) and np.all(np.isfinite(t)) and np.isfinite(d) and d > 0:
                        c.target, c.distance, c.yaw, c.pitch = t, d, float(look["yaw"]), float(look["pitch"])
                        c.ortho, c.on_axis, c.before = bool(look.get("ortho")), bool(look.get("axis")), False
                v.through = look.get("through")
            except (TypeError, ValueError, KeyError):
                pass
            v.wants = "shot" if look.get("start") == "shot" else ""
            if look.get("shading") in cast(Any, self).SHADINGS:
                v.shading = look["shading"]
        return v

    def set_views(self, spots: list[tuple[int, tuple[int, int, int, int] | None, dict]], away: tuple[int, ...] = ()) -> list[int]:
        """Show exactly these views: (id, rect or None for the whole viewport, look), the main one first. ``away``: views that
        are kept but not drawn now (another area fills the window). Returns the new ones' ids."""
        ids = [s[0] for s in spots]
        if not ids:
            return []
        self.settle()
        by = {v.id: v for v in (*self.view_list, *self.views_away)}
        new = [i for i in ids if i not in by]
        for i, r, look in spots:
            if i not in by:
                by[i] = self._born(i, r, look)
        moved = bool(new) or ids != [v.id for v in self.view_list]
        self.view_list = [by[i] for i in ids]
        self.views_away = [by[i] for i in away if i in by]
        if self.view_now.id not in ids:
            self.activate(ids[0])
        for v in by.values():
            if v.id not in ids:
                v._rendered = None  # its renderer goes with it
        for i, r, _look in spots:
            moved |= by[i].rect != r
            by[i].rect = r
        if moved:
            self.update()
        return new

    def keep_main(self, id_: int) -> None:
        """Another layout comes: only the main view goes along, as number ``id_``."""
        main = self.view_list[0]
        self.view_list = [main]
        self.views_away = []
        self.activate(main.id)
        main.id = id_


__all__ = ["HEAD", "LIVE", "ViewPane", "ViewPanes"]
