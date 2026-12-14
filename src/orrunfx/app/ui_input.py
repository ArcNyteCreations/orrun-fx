# SPDX-License-Identifier: GPL-3.0-or-later
"""Mouse and keyboard for a driver, through the live link: the hands-on AI judges use the real app with these.

Clicks, drags, wheel turns, keys and typed text enter through Qt's own input path (the same one a real mouse
uses), so menus, popups, hover, tooltips, shortcuts and drag thresholds behave as they do for a person. Points
are window pixels, the ones ``dump_ui(at=True)`` prints after ``@``, and ``ui_shot`` saves the window at that same
scale, so a driver can click what it read or what it saw. Nothing moves the real cursor and the window does not
have to be in front, so several judges can work on one PC while its owner keeps using it.

Off unless the app starts with ``--agent-input``: an ordinary agent edits the scene through commands and never
clicks around the artist's window.
"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QKeySequence, QPainter, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

BUTTONS = {"left": Qt.LeftButton, "right": Qt.RightButton, "middle": Qt.MiddleButton}
MODIFIERS = {"ctrl": Qt.ControlModifier, "control": Qt.ControlModifier, "shift": Qt.ShiftModifier,
             "alt": Qt.AltModifier, "meta": Qt.MetaModifier, "super": Qt.MetaModifier, "cmd": Qt.ControlModifier}
# xdotool / X11 key names (the Linux judge harness used them) to the names QKeySequence reads
KEY_NAMES = {"escape": "Esc", "esc": "Esc", "return": "Return", "enter": "Enter", "kp_enter": "Enter",
             "space": "Space", "backspace": "Backspace", "delete": "Del", "del": "Del", "tab": "Tab",
             "page_up": "PgUp", "prior": "PgUp", "pgup": "PgUp", "page_down": "PgDown", "next": "PgDown",
             "pgdown": "PgDown", "home": "Home", "end": "End", "insert": "Ins", "left": "Left", "right": "Right",
             "up": "Up", "down": "Down", "minus": "-", "plus": "+", "equal": "=", "comma": ",", "period": ".",
             "slash": "/", "backslash": "\\", "grave": "`", "asciitilde": "~", "bracketleft": "[",
             "bracketright": "]", "semicolon": ";", "apostrophe": "'", "menu": "Menu"}
MAX_TEXT = 2000
MAX_DRAG_STEPS = 60
MODAL_WAIT = 8.0  # seconds before a click that opened a modal dialog answers "waiting on a dialog"


class InputError(ValueError):
    pass


def parse_key(combo: str) -> tuple[Qt.Key, Qt.KeyboardModifier]:
    """"ctrl+shift+z", "Escape", "F3", "shift+a", "space" -> (key, modifiers)."""
    parts = [p for p in str(combo).replace(" ", "").split("+") if p] if combo != "+" else ["+"]
    if not parts:
        raise InputError("empty key")
    mods = Qt.KeyboardModifier.NoModifier
    for p in parts[:-1]:
        m = MODIFIERS.get(p.lower())
        if m is None:
            raise InputError(f"unknown modifier {p!r} in {combo!r}: use ctrl, shift, alt or meta")
        mods |= m
    last = parts[-1]
    name = KEY_NAMES.get(last.lower(), last)
    if len(name) == 1:
        name = name.upper()
    seq = QKeySequence.fromString(name, QKeySequence.PortableText)
    if seq.count() != 1:
        raise InputError(f"unknown key {last!r} in {combo!r}")
    kc = seq[0]
    key = kc.key()
    if key == Qt.Key_unknown:
        raise InputError(f"unknown key {last!r} in {combo!r}")
    return key, mods | kc.keyboardModifiers()


class UiInput:
    """The driver's hands on one main window. Every method runs on the UI thread (AgentLink.on_ui)."""

    def __init__(self, root: QWidget, out_dir: Path | None = None):
        self.root = root
        self.out_dir = out_dir
        self.pointer: QPoint | None = None  # the driver's pointer, in screen coordinates (not the PC's cursor)

    def pointer_pos(self) -> QPoint:
        """Where the driver's pointer is: menus the app opens "at the cursor" (Shift+A, Z) open there."""
        return QPoint(self.pointer) if self.pointer is not None else self.root.mapToGlobal(self.root.rect().center())

    # -- where a point lands -----------------------------------------------------------------
    def _overlays(self) -> list[QWidget]:
        """Visible windows above the main one, topmost first: the open popup (menus, combos), a modal dialog,
        then other dialogs and floating tool windows."""
        out: list[QWidget] = []
        for w in (QApplication.activePopupWidget(), QApplication.activeModalWidget()):
            if w is not None and w not in out and w.isVisible():
                out.append(w)
        for w in QApplication.topLevelWidgets():
            if (w is not self.root and w not in out and w.isVisible() and w.isWindow()
                    and w.windowHandle() is not None and not w.windowType() == Qt.ToolTip):
                out.append(w)
        return out

    def _check_point(self, x, y) -> QPoint:
        try:
            x, y = int(round(float(x))), int(round(float(y)))
        except (TypeError, ValueError):
            raise InputError(f"x and y must be numbers, not {x!r}, {y!r}") from None
        w, h = self.root.width(), self.root.height()
        if not (0 <= x < w and 0 <= y < h):
            raise InputError(f"({x}, {y}) is outside the window ({w}x{h}); points are window pixels as dump_ui prints")
        return QPoint(x, y)

    def _target(self, x, y):
        """(QWindow, local point, top-level widget) for a window point."""
        p = self._check_point(x, y)
        g = self.root.mapToGlobal(p)
        self.pointer = QPoint(g)
        popup = QApplication.activePopupWidget()
        for w in self._overlays():
            if w.frameGeometry().contains(g) or w is popup:  # a click outside an open popup goes to it: it closes
                return w.windowHandle(), w.mapFromGlobal(g), w
        return self.root.windowHandle(), p, self.root

    def _key_window(self):
        from shiboken6 import isValid

        for w in (QApplication.activePopupWidget(), QApplication.activeModalWidget(), QApplication.activeWindow()):
            try:
                if w is not None and isValid(w) and w.isVisible():
                    h = w.windowHandle()
                    if h is not None and isValid(h):
                        return h
            except RuntimeError:  # a window closed a moment ago
                continue
        return self.root.windowHandle()

    def _activate(self) -> None:
        """Shortcuts only fire in the active window. Make ours active for Qt without taking the PC's focus."""
        if QApplication.activeWindow() is None or QApplication.activeWindow() is not self.root and \
                QApplication.activePopupWidget() is None and QApplication.activeModalWidget() is None:
            set_active = getattr(QApplication, "setActiveWindow", None)  # deprecated in Qt 6.5 but still there
            if set_active is not None:
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    set_active(self.root)
            else:
                self.root.activateWindow()

    @staticmethod
    def _settle(ms: int = 30) -> None:
        QApplication.processEvents()
        if ms:
            QTest.qWait(ms)

    def _done(self, what: str, **extra) -> dict:
        self._settle(60)
        focus = QApplication.focusWidget()
        popup = QApplication.activePopupWidget()
        out = {"ok": True, "did": what, "focus": type(focus).__name__ if focus is not None else None,
               "popup_open": popup is not None}
        out.update(extra)
        return out

    # -- mouse ------------------------------------------------------------------------------
    def click(self, x, y, button: str = "left", double: bool = False, modifiers: str = "") -> dict:
        """Click at window pixel (x, y). button: left, right or middle; double: a double click;
        modifiers: "ctrl", "shift", "alt" or several joined by + (held during the click)."""
        b = BUTTONS.get(str(button).lower())
        if b is None:
            raise InputError(f"button must be left, right or middle, not {button!r}")
        mods = _mods(modifiers)
        self._activate()
        win, pos, _ = self._target(x, y)
        QTest.mouseMove(win, pos)
        self._settle()
        try:  # a click can close the window it went to (an item in a drop-down)
            QTest.mouseClick(win, b, mods, pos)
            if double:
                QTest.mouseDClick(win, b, mods, pos)
        except RuntimeError:
            pass
        return self._done(f"{'double ' if double else ''}{button} click at {int(x)},{int(y)}")

    def hover(self, x, y, wait: float = 1.2) -> dict:
        """Rest the pointer at (x, y) for `wait` seconds (tooltips, hover highlights)."""
        win, pos, _ = self._target(x, y)
        QTest.mouseMove(win, pos)
        QTest.qWait(int(max(0.0, min(float(wait), 10.0)) * 1000))
        from PySide6.QtWidgets import QToolTip

        tip = QToolTip.text() if QToolTip.isVisible() else ""
        return self._done(f"hover at {int(x)},{int(y)}", tooltip=tip)

    def drag(self, x1, y1, x2, y2, button: str = "left", steps: int = 12, modifiers: str = "") -> dict:
        """Press at (x1, y1), move in `steps` steps to (x2, y2), release: sliders, gizmos, wires, orbit (middle)."""
        b = BUTTONS.get(str(button).lower())
        if b is None:
            raise InputError(f"button must be left, right or middle, not {button!r}")
        mods = _mods(modifiers)
        steps = max(1, min(int(steps), MAX_DRAG_STEPS))
        self._activate()
        win, a, top = self._target(x1, y1)
        end = self._check_point(x2, y2)
        g_end = self.root.mapToGlobal(end)
        b_local = top.mapFromGlobal(g_end)
        QTest.mouseMove(win, a)
        QTest.mousePress(win, b, mods, a)
        self._settle(40)
        for i in range(1, steps + 1):
            t = i / steps
            p = QPoint(round(a.x() + (b_local.x() - a.x()) * t), round(a.y() + (b_local.y() - a.y()) * t))
            QTest.mouseMove(win, p)
            self._settle(16)
        try:
            QTest.mouseRelease(win, b, mods, b_local)
        except RuntimeError:  # the drop closed the window it started in
            pass
        return self._done(f"{button} drag {int(x1)},{int(y1)} -> {int(x2)},{int(y2)}")

    def scroll(self, x, y, direction: str = "down", clicks: int = 3, modifiers: str = "") -> dict:
        """Turn the wheel at (x, y): direction up, down, left or right, `clicks` notches (zoom, lists, values)."""
        d = str(direction).lower()
        if d not in ("up", "down", "left", "right"):
            raise InputError(f"direction must be up, down, left or right, not {direction!r}")
        clicks = max(1, min(int(clicks), 50))
        mods = _mods(modifiers)
        _, pos, top = self._target(x, y)
        child = top.childAt(pos) or top
        local = child.mapFrom(top, pos)
        glob = top.mapToGlobal(pos)
        dx, dy = {"up": (0, 120), "down": (0, -120), "left": (120, 0), "right": (-120, 0)}[d]
        for _ in range(clicks):
            ev = QWheelEvent(QPointF(local), QPointF(glob), QPoint(0, 0), QPoint(dx, dy), Qt.NoButton, mods,
                             Qt.NoScrollPhase, False)
            QApplication.sendEvent(child, ev)
            self._settle(20)
        return self._done(f"scroll {d} x{clicks} at {int(x)},{int(y)}", widget=type(child).__name__)

    # -- keyboard ---------------------------------------------------------------------------
    def key(self, keys: str) -> dict:
        """Press keys: one combo or several separated by spaces, e.g. "ctrl+k", "Escape", "shift+a", "Tab Tab"."""
        combos = str(keys).split()
        if not combos:
            raise InputError("no key given")
        parsed = [parse_key(c) for c in combos[:40]]
        self._activate()
        for k, m in parsed:
            try:  # a key can close the window it went to (Escape on a drop-down deletes the list's window)
                QTest.keyPress(self._key_window(), k, m)
            except RuntimeError:
                pass
            self._settle(0)
            try:
                QTest.keyRelease(self._key_window(), k, m)
            except RuntimeError:
                pass
            self._settle(40)
        return self._done(f"keys {' '.join(combos[:40])}")

    def type(self, text: str) -> dict:
        """Type text into whatever has keyboard focus (a search field, a value, the node palette)."""
        text = str(text)
        if len(text) > MAX_TEXT:
            raise InputError(f"text is {len(text)} characters; type at most {MAX_TEXT} at once")
        self._activate()
        win = self._key_window()
        top = next((w for w in QApplication.topLevelWidgets() if w.windowHandle() is win), self.root)
        target = QApplication.focusWidget() or top.focusWidget() or top
        QTest.keyClicks(target, text, Qt.NoModifier, 10)  # text goes to the focused field, like typing does
        return self._done(f"typed {len(text)} characters")

    # -- window -----------------------------------------------------------------------------
    def resize(self, width, height) -> dict:
        """Resize the main window to width x height pixels (try a 1366x768 laptop, then 1920x1080)."""
        w, h = int(width), int(height)
        if not (640 <= w <= 7680 and 400 <= h <= 4320):
            raise InputError("width must be 640-7680 and height 400-4320")
        if self.root.isMaximized() or self.root.isFullScreen():
            self.root.showNormal()
        self.root.resize(w, h)
        self._settle(200)
        return self._done(f"resized to {self.root.width()}x{self.root.height()}",
                          width=self.root.width(), height=self.root.height())

    def shot(self, path: str | None = None, width: int | None = None) -> dict:
        """The whole window as the person sees it, open menus, popups, tooltips and dialogs drawn in, at window
        pixels (the same points click takes). width: scale down to this many pixels wide (keeps clicks easy:
        divide). Returns {image, width, height, scale}."""
        self._settle(30)
        dpr = self.root.devicePixelRatioF() or 1.0
        img = QImage(self.root.size(), QImage.Format_RGB32)
        img.fill(Qt.black)
        painter = QPainter(img)
        painter.drawPixmap(0, 0, _logical(self.root.grab(), self.root.size()))
        overlays = [w for w in self._overlays()]
        from PySide6.QtWidgets import QToolTip

        if QToolTip.isVisible():
            for w in QApplication.topLevelWidgets():
                if w.windowType() == Qt.ToolTip and w.isVisible():
                    overlays.append(w)
        for w in reversed(overlays):  # bottom first, so the open popup ends on top
            at = self.root.mapFromGlobal(w.mapToGlobal(QPoint(0, 0)))
            painter.drawPixmap(at, _logical(w.grab(), w.size()))
        painter.end()
        scale = 1.0
        if width:
            width = int(width)
            if 256 <= width < img.width():
                scale = width / img.width()
                img = img.scaledToWidth(width, Qt.SmoothTransformation)
        if path is None:
            base = self.out_dir or Path(QGuiApplication.applicationDirPath())
            path = str(Path(base) / f"shot-{time.strftime('%H%M%S')}.png")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if not img.save(str(path)):
            raise InputError(f"could not save the picture to {path}")
        return {"image": str(path), "width": img.width(), "height": img.height(), "scale": scale,
                "device_pixel_ratio": dpr,
                "caption": f"the whole window at {img.width()}x{img.height()}"
                           + (f" (scaled {scale:.3f}: divide picture pixels by it to click)" if scale != 1 else "")}


def _mods(spec: str):
    mods = Qt.KeyboardModifier.NoModifier
    for p in [p for p in str(spec or "").replace(" ", "").split("+") if p]:
        m = MODIFIERS.get(p.lower())
        if m is None:
            raise InputError(f"unknown modifier {p!r}: use ctrl, shift, alt or meta")
        mods |= m
    return mods


def _logical(pix, size):
    """A grabbed pixmap at window pixels (a HiDPI screen grabs at 1.25x, 1.5x...)."""
    if pix.width() != size.width() or pix.height() != size.height():
        pix = pix.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    return pix


TOOLS = ("ui_click", "ui_hover", "ui_drag", "ui_scroll", "ui_key", "ui_type", "ui_resize", "ui_shot")


def link_tools(window, link, out_dir: Path | None = None) -> dict:
    """The live link's input tools for ``window`` (each runs on the UI thread and waits for it)."""
    hands = UiInput(window, out_dir)
    # The app opens some menus at QCursor.pos() (Shift+A, Z): in this mode that is the driver's pointer, never
    # the PC's own cursor, which the owner may be using elsewhere on the screen.
    from PySide6.QtGui import QCursor

    QCursor.pos = staticmethod(lambda *_a: hands.pointer_pos())

    # Dialogs drawn by Qt, not the OS: a native file dialog takes no Qt input, so a judge could never close it
    QApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)

    def modal_state() -> dict:
        m = QApplication.activeModalWidget()
        return {"ok": True, "modal_open": (m.windowTitle() or m.objectName() or type(m).__name__) if m else None}

    def on_ui(fn):
        def call(**kw):
            from concurrent.futures import Future
            from concurrent.futures import TimeoutError as Waited

            from ..core.commands import CommandError

            if not link.enabled:
                raise CommandError("agents are paused in this app")
            fut: Future = Future()
            link._ui.emit(lambda: fn(**kw), fut)
            try:
                return fut.result(timeout=MODAL_WAIT)
            except InputError as e:
                raise CommandError(str(e)) from None
            except Waited:
                # the action opened a dialog that waits for an answer (exec()): the UI still runs inside it, so
                # say so instead of hanging; the next click or key goes to the dialog
                state = link.on_ui(modal_state, timeout=30.0)
                state["did"] = f"{fn.__name__} started; it is waiting on a dialog"
                return state
        call.__doc__ = fn.__doc__
        return call

    return {"ui_click": on_ui(hands.click), "ui_hover": on_ui(hands.hover), "ui_drag": on_ui(hands.drag),
            "ui_scroll": on_ui(hands.scroll), "ui_key": on_ui(hands.key), "ui_type": on_ui(hands.type),
            "ui_resize": on_ui(hands.resize), "ui_shot": on_ui(hands.shot)}
