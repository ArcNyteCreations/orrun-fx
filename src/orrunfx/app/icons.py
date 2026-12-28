# SPDX-License-Identifier: GPL-3.0-or-later
"""Icons: Blender's GPL icon set (see icons/blender/README.md) and a few of our own (icons/orrun), tinted with
theme colours."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QApplication, QWidget

from .theme import TOKENS

ICON_DIR = Path(__file__).parent / "icons" / "blender"
OWN_DIR = Path(__file__).parent / "icons" / "orrun"  # tools Blender draws as coloured art, and view controls


def available() -> list[str]:
    return sorted(p.stem for d in (ICON_DIR, OWN_DIR) for p in d.glob("*.svg"))


def pixmap(name: str, colour: str, size: int = 16, ratio: float = 2.0) -> QPixmap:
    """The icon drawn in one colour (hex or token name), keeping its aspect ratio. Cached by the colour's value,
    so a theme or Appearance switch draws new icons rather than reusing the old colour."""
    return _pixmap(name, TOKENS.get(colour, colour), size, ratio)


@lru_cache(maxsize=512)
def _pixmap(name: str, colour: str, size: int, ratio: float) -> QPixmap:
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        path = OWN_DIR / f"{name}.svg"
    if not path.exists():
        raise KeyError(f"no icon named {name!r}")
    px = round(size * ratio)
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    r = QSvgRenderer(str(path))
    vb = r.viewBoxF()
    s = px / max(vb.width(), vb.height())
    w, h = vb.width() * s, vb.height() * s
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF((px - w) / 2, (px - h) / 2, w, h))
    p.setCompositionMode(QPainter.CompositionMode_SourceIn)
    p.fillRect(pm.rect(), QColor(colour))
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def icon(name: str, colour: str = "text", active: str = "text.hi", size: int = 16) -> QIcon:
    """A QIcon with normal, hover/checked and disabled colours from the theme (cached by the colours' values)."""
    ic = _icon(name, TOKENS.get(colour, colour), TOKENS.get(active, active), TOKENS["text.disabled"], size)
    _MADE[ic.cacheKey()] = (name, colour, active, size)
    return ic


_MADE: dict[int, tuple[str, str, str, int]] = {}  # an icon's key -> what it was asked for (copies keep the key)


def recolour() -> None:
    """After a theme change: every button and menu entry gets its icon again in the new colours."""
    for w in QApplication.allWidgets():
        if isinstance(w, QAbstractButton):  # through the class: some of our widgets have an ``icon`` of their own
            spec = _MADE.get(QAbstractButton.icon(w).cacheKey())
            if spec is not None:
                QAbstractButton.setIcon(w, icon(*spec))
        for a in QWidget.actions(w):
            spec = _MADE.get(a.icon().cacheKey())
            if spec is not None:
                a.setIcon(icon(*spec))


@lru_cache(maxsize=256)
def _icon(name: str, colour: str, active: str, disabled: str, size: int) -> QIcon:
    ic = QIcon()
    ic.addPixmap(pixmap(name, colour, size), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pixmap(name, active, size), QIcon.Normal, QIcon.On)
    ic.addPixmap(pixmap(name, active, size), QIcon.Active, QIcon.Off)
    ic.addPixmap(pixmap(name, active, size), QIcon.Active, QIcon.On)
    ic.addPixmap(pixmap(name, disabled, size), QIcon.Disabled, QIcon.Off)
    return ic
