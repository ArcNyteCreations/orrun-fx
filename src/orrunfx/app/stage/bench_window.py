"""A bench's panels in a window of their own (bible section 2, "second window").

"Send to a window" on the pinned frame's menu moves its panels out of the Stage into a top-level window, for a
second monitor. The window keeps the obsidian glass: it lays the blurred shot (the Stage's Backdrop) under itself
and paints one glass slab over it, so the panels read the same as in the Stage. Closing it puts the panels back in
the frame they came from. Where it sat is remembered per bench; if its screen goes away it moves to the primary
screen.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from .components import StageButton
from .glass import paint_glass

PAD = 10  # the glass slab's margin inside the window: a band of blurred shot shows around it
MIN_SIZE = (360, 280)


def on_some_screen(r: QRect, screens: list[QRect]) -> bool:
    """True when at least a 64 x 64 corner of ``r`` (its title bar side) lies on one of the screens."""
    grip = QRect(r.left(), r.top(), min(r.width(), 64), min(r.height(), 64))
    return any(s.intersected(grip).width() >= min(64, r.width()) // 2 and s.intersected(grip).height() > 0
               for s in screens)


def keep_on_screen(r: QRect, screens: list[QRect], primary: QRect) -> QRect:
    """``r`` when it is reachable, else the same size centred on the primary screen (clamped to it)."""
    if r.isValid() and on_some_screen(r, screens):
        return r
    w = max(MIN_SIZE[0], min(r.width() if r.isValid() else 640, primary.width()))
    h = max(MIN_SIZE[1], min(r.height() if r.isValid() else 720, primary.height()))
    w, h = min(w, primary.width()), min(h, primary.height())
    return QRect(primary.x() + (primary.width() - w) // 2, primary.y() + (primary.height() - h) // 2, w, h)


class BenchWindow(QWidget):
    """Tabs of panels in a top-level window. ``bodies``: name -> panel widget (taken out of their drawers);
    ``on_close(geometry)`` hands them back."""

    def __init__(self, parent: QWidget, title: str, bodies: dict[str, QWidget], backdrop,
                 on_close: Callable[[QRect], None]):
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("stageBenchWindow")
        self.setWindowTitle(title)
        self.setMinimumSize(*MIN_SIZE)
        self.backdrop = backdrop
        self.bodies = dict(bodies)
        self._on_close = on_close
        self._closing = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(PAD + 8, PAD + 6, PAD + 8, PAD + 6)
        lay.setSpacing(6)
        tabs = QHBoxLayout()
        tabs.setSpacing(4)
        self.tab_buttons: dict[str, StageButton] = {}
        self.stack = QStackedWidget()
        for name, body in self.bodies.items():
            b = StageButton(name, f"Show {name}", checkable=True)
            b.setObjectName("benchWindowTab")
            b.clicked.connect(lambda _=False, n=name: self.show_tab(n))
            tabs.addWidget(b)
            self.tab_buttons[name] = b
            body.setParent(None)
            self.stack.addWidget(body)
            body.show()
        tabs.addStretch(1)
        self.back_btn = StageButton("Back to the shot", "Close this window: its panels go back into the Stage")
        self.back_btn.setObjectName("benchWindowBack")
        self.back_btn.clicked.connect(self.close)
        tabs.addWidget(self.back_btn)
        lay.addLayout(tabs)
        lay.addWidget(self.stack, 1)
        if self.bodies:
            self.show_tab(next(iter(self.bodies)))
        if backdrop is not None and self not in backdrop.panels:
            backdrop.panels.append(self)  # repainted with each new blurred frame
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            app.screenRemoved.connect(self._screen_removed)

    def show_tab(self, name: str) -> None:
        if name not in self.bodies:
            return
        self.stack.setCurrentWidget(self.bodies[name])
        for n, b in self.tab_buttons.items():
            b.setChecked(n == name)

    def current(self) -> str | None:
        w = self.stack.currentWidget()
        return next((n for n, b in self.bodies.items() if b is w), None)

    def place(self, saved: QRect | None) -> None:
        """Put the window where it was for this bench, or beside the main window on the screen with most room."""
        screens = [s.availableGeometry() for s in QGuiApplication.screens()]
        primary = QGuiApplication.primaryScreen().availableGeometry()
        if saved is None or not saved.isValid():
            parent = self.parentWidget()
            main = parent.window().frameGeometry() if parent is not None else primary
            others = [s for s in screens if not s.intersects(main)]
            target = others[0] if others else primary
            w, h = min(720, target.width()), min(860, target.height())
            saved = QRect(target.center().x() - w // 2, target.center().y() - h // 2, w, h)
        self.setGeometry(keep_on_screen(saved, screens, primary))

    def _screen_removed(self, _screen) -> None:
        screens = [s.availableGeometry() for s in QGuiApplication.screens()]
        primary = QGuiApplication.primaryScreen()
        if primary is None:
            return
        r = keep_on_screen(self.geometry(), screens, primary.availableGeometry())
        if r != self.geometry():
            self.setGeometry(r)

    def take_bodies(self) -> dict[str, QWidget]:
        """Hand the panels back (they leave the window)."""
        out = {}
        for name, body in self.bodies.items():
            self.stack.removeWidget(body)
            body.setParent(None)
            out[name] = body
        self.bodies = {}
        return out

    def closeEvent(self, e) -> None:
        if not self._closing:
            self._closing = True
            app = QGuiApplication.instance()
            if isinstance(app, QGuiApplication):
                try:
                    app.screenRemoved.disconnect(self._screen_removed)
                except (RuntimeError, TypeError):
                    pass
            if self.backdrop is not None and self in self.backdrop.panels:
                self.backdrop.panels.remove(self)
            self._on_close(self.geometry())
        super().closeEvent(e)

    # -- the blurred shot under one obsidian glass slab ----------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        img = getattr(self.backdrop, "image", None) if self.backdrop is not None else None
        full = QRectF(self.rect())
        if img is not None and not img.isNull():
            p.drawImage(full, img, QRectF(img.rect()))
        else:
            p.fillRect(self.rect(), QColor(8, 9, 10))
        slab = full.adjusted(PAD, PAD, -PAD, -PAD)
        behind = None
        if img is not None and not img.isNull():
            sx, sy = img.width() / max(1.0, full.width()), img.height() / max(1.0, full.height())
            behind = (img, QRectF(slab.x() * sx, slab.y() * sy, slab.width() * sx, slab.height() * sy))
        paint_glass(p, slab, "drawer", False, None, False, behind, True)
        p.end()


__all__ = ["BenchWindow", "keep_on_screen", "on_some_screen"]
