# SPDX-License-Identifier: GPL-3.0-or-later
"""The Gamma Qt style: one painter for every stock Qt control in Stage (glass-look judges, 2026-12-15, item 1).

The judges found the "web app" look on the Qt side: identical flat rounded chips with a grey 1 px border, flat
fills, one font weight. Stylesheets draw that look, so in Stage the stylesheet keeps only colours, fonts and
spacing (theme.strip_painted) and this proxy over Fusion paints the controls from the same tokens and geometry as
the GPU glass (glass_tokens.py):

- buttons: polished obsidian with one top-left cut (CUT_SMALL) and a lit 1 px edge; flat buttons (icon, ghost,
  menu, tabs) have no face until hovered; labels are tracked capitals (the v3 mockup's type)
- menus and tooltips: an obsidian bed, one top-left cut, a dark keyline and a lit 1 px rim; no radius, no shadow;
  section headers in tracked capitals, shortcuts right-aligned in dim mono; rows are 32 px click targets
- fields (line edits, spin boxes, combo boxes): the edit box's field bed and edge; numbers right-aligned mono
- scroll bars: an 8 px square thumb, no arrows; check boxes: a square with the amber latch square inside

Lines sit on the device pixel grid (glass_tokens.snap). Latch squares and focus rings on buttons stay with
glass.LatchMarks, so every button latches and focuses one way. Colours always come from theme.TOKENS at paint
time, so Light glass and custom themes reach this painter as they reach the GPU glass.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QProxyStyle,
    QPushButton,
    QStyle,
    QStyleFactory,
    QStyleOption,
    QStyleOptionComplex,
    QStyleOptionMenuItem,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)

from .. import glass_tokens as G
from ..theme import MIN_TARGET, TOKENS
from .glass import colour, cut_path, paint_obsidian

PE = QStyle.PrimitiveElement
CE = QStyle.ControlElement
CC = QStyle.ComplexControl
SC = QStyle.SubControl
PM = QStyle.PixelMetric
CT = QStyle.ContentsType
SH = QStyle.StyleHint
S = QStyle.StateFlag
A = Qt.AlignmentFlag

# buttons with no face until hovered: icon buttons, text links, menu titles, tabs and the panel headers
FLAT = {"icon", "ghost", "menu", "tab", "propTab", "panelHeader", "tool", "palette", "stageFlat"}
MENU_ROW = MIN_TARGET  # every menu row is a click target (bible "Targets")
CAPS_MAX = 22  # longer button texts are sentences or names: they keep their case
TRACK = 1.0  # px of letter spacing on capitals


def _c(key: str) -> QColor:
    return colour(str(TOKENS[key]))


def caps_font(f: QFont) -> QFont:
    """The button and header type: the same face and size in tracked capitals (v3 mockup)."""
    f = QFont(f)
    f.setCapitalization(QFont.Capitalization.AllUppercase)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, TRACK)
    return f


def mono_font(size: int) -> QFont:
    f = QFont()
    fams = [x.strip().strip("'") for x in str(TOKENS["font.readout"]).split(",")]
    f.setFamilies([x for x in fams if x != "monospace"] + ["DejaVu Sans Mono"])
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(max(12, size))
    return f


def wants_caps(text: str, w: QWidget | None) -> bool:
    """Short words on buttons go to capitals; names, paths and sentences keep their case. A widget can say
    either way with the ``caps`` property."""
    if w is not None:
        v = w.property("caps")
        if v is not None:
            return bool(v)
    t = text.replace("&", "").strip()
    return 0 < len(t) <= CAPS_MAX and len(t.split()) <= 3 and not any(ch in t for ch in "._/\\:@")


def _snap_rect(r: QRectF, dpr: float) -> QRectF:
    """A 1 px outline's rectangle with its lines on device pixel centres."""
    h = 0.5 / dpr
    return QRectF(G.snap(r.left(), dpr) + h, G.snap(r.top(), dpr) + h,
                  G.snap(r.width(), dpr) - 2 * h, G.snap(r.height(), dpr) - 2 * h)


def _dpr(w: QWidget | None) -> float:
    return float(w.devicePixelRatioF()) if w is not None else 1.0


def lit_rim(p: QPainter, path: QPainterPath, r: QRectF, cut: float) -> None:
    """The Qt side of the glass rim (judges: lit 1 px rim): a dark keyline on the outline, then one lit line
    just inside it, bright at the top-left cut and fading along the top and down the left."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(_c("obsidian.keyline"), G.RIM_PX))
    p.drawPath(path)
    p.setPen(QPen(_c("obsidian.edge"), G.RIM_PX))
    p.drawPath(cut_path(r.adjusted(1, 1, -1, -1), max(0.0, cut - 0.4)))
    c = max(0.0, min(cut, r.width() / 2, r.height() / 2))
    lip = QPainterPath(QPointF(r.left() + 1, r.bottom() - 2))
    lip.lineTo(r.left() + 1, r.top() + 1 + c)
    lip.lineTo(r.left() + 1 + c, r.top() + 1)
    lip.lineTo(r.right() - 2, r.top() + 1)
    reach = min(max(r.width(), r.height()), 260.0)
    g = QLinearGradient(r.topLeft(), r.topLeft() + QPointF(reach, reach))
    on = _c("obsidian.lit")
    off = QColor(on)
    off.setAlphaF(0.06)
    g.setColorAt(0.0, on)
    g.setColorAt(1.0, off)
    p.setPen(QPen(QBrush(g), G.RIM_PX))
    p.drawPath(lip)
    p.restore()


def obsidian_bed(p: QPainter, r: QRectF, cut: float) -> QPainterPath:
    """A menu or tooltip body: the obsidian gradient, opaque (pop-ups cannot blur the shot), then the lit rim."""
    path = cut_path(r, cut)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    g = QLinearGradient(r.topLeft(), r.bottomLeft())
    top = _c("glass.menu")
    g.setColorAt(0.0, top)
    g.setColorAt(1.0, _c("obsidian.bottom") if top.lightness() < 128 else top.darker(108))
    p.fillPath(path, QBrush(g))
    p.restore()
    lit_rim(p, path, r, cut)
    return path


def field_bed(p: QPainter, r: QRectF, focused: bool, enabled: bool = True, dpr: float = 1.0) -> None:
    """A text field: the edit box's dark bed and its edge (the edge is what says "you can type here"); focus is
    the amber ring inside white, as on every control."""
    p.save()
    s = _snap_rect(r, dpr)
    p.fillRect(s, _c("field.bed"))
    edge = _c("field.edge")
    if not enabled:
        edge.setAlphaF(edge.alphaF() * 0.45)
    p.setPen(QPen(edge, 1.0 / dpr if dpr > 1 else 1.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(s)
    if focused:
        p.setPen(QPen(_c("focus.outline"), 1.5))
        p.drawRect(s.adjusted(1, 1, -1, -1))
        p.setPen(QPen(_c("focus.ring"), 1.5))
        p.drawRect(s.adjusted(2.5, 2.5, -2.5, -2.5))
    p.restore()


def chevron(p: QPainter, c: QPointF, size: float, down: bool, col: QColor) -> None:
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QPen(col, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin))
    s = size / 2
    path = QPainterPath()
    if down:
        path.moveTo(c.x() - s, c.y() - s / 2)
        path.lineTo(c.x(), c.y() + s / 2)
        path.lineTo(c.x() + s, c.y() - s / 2)
    else:  # right
        path.moveTo(c.x() - s / 2, c.y() - s)
        path.lineTo(c.x() + s / 2, c.y())
        path.lineTo(c.x() - s / 2, c.y() + s)
    p.drawPath(path)
    p.restore()


def _safe(fn):
    """An error inside a Qt style override is a hard crash in PySide; fall back to Fusion and say so once."""
    import functools

    @functools.wraps(fn)
    def run(self, *a, **k):
        try:
            return fn(self, *a, **k)
        except Exception as e:  # noqa: BLE001 - any error: never take the app down from the painter
            if fn.__name__ not in self._failed:
                self._failed.add(fn.__name__)
                import logging

                logging.getLogger(__name__).exception("Gamma style %s failed; using Fusion: %s", fn.__name__, e)
            return getattr(QProxyStyle, fn.__name__)(self, *a, **k)

    return run


class GammaStyle(QProxyStyle):
    """Fusion with every control redrawn in the Gamma material (see the module notes)."""

    def __init__(self) -> None:
        super().__init__(QStyleFactory.create("Fusion"))
        self.setObjectName("gamma")
        self._failed: set[str] = set()  # overrides that raised once (logged, then Fusion)

    # -- sizes ---------------------------------------------------------------------------------------------------
    @_safe
    def pixelMetric(self, m, opt=None, w=None) -> int:
        if m in (PM.PM_ScrollBarExtent,):
            return 8
        if m == PM.PM_ScrollBarSliderMin:
            return 24
        if m in (PM.PM_MenuPanelWidth, PM.PM_DefaultFrameWidth, PM.PM_SpinBoxFrameWidth, PM.PM_ComboBoxFrameWidth):
            return 1
        if m in (PM.PM_MenuHMargin, PM.PM_MenuVMargin):
            return 4
        if m == PM.PM_ToolTipLabelFrameWidth:
            return 6
        if m in (PM.PM_ButtonShiftHorizontal,):
            return 0
        if m == PM.PM_ButtonShiftVertical:
            return 1  # a press sinks one pixel, like the StageButtons
        if m in (PM.PM_IndicatorWidth, PM.PM_IndicatorHeight, PM.PM_ExclusiveIndicatorWidth,
                 PM.PM_ExclusiveIndicatorHeight):
            return 14
        return super().pixelMetric(m, opt, w)

    @_safe
    def styleHint(self, h, opt=None, w=None, ret=None) -> int:
        if h == SH.SH_ToolTipLabel_Opacity:
            return 255
        if h in (SH.SH_Menu_FlashTriggeredItem, SH.SH_Menu_FadeOutOnHide, SH.SH_Widget_Animate):
            return 0  # no idle motion and no fades (owner)
        if h == SH.SH_ComboBox_Popup:
            return 0  # a plain list under the field, not a menu that jumps to the current item
        return super().styleHint(h, opt, w, ret)

    @_safe
    def sizeFromContents(self, ct, opt, size: QSize, w=None) -> QSize:
        s = super().sizeFromContents(ct, opt, size, w)  # ty: ignore[invalid-argument-type]
        if ct in (CT.CT_PushButton, CT.CT_ToolButton) and opt is not None:
            text = getattr(opt, "text", "") or ""
            if text and wants_caps(text, w) and w is not None:
                f = w.font()
                grow = (QFontMetrics(caps_font(f)).horizontalAdvance(text.replace("&", ""))
                        - QFontMetrics(f).horizontalAdvance(text.replace("&", "")))
                s.setWidth(s.width() + max(0, int(grow) + 6))
        elif ct == CT.CT_TabBarTab and w is not None and getattr(opt, "text", ""):  # the words are drawn in capitals
            f = w.font()
            s.setWidth(s.width() + max(0, QFontMetrics(caps_font(f)).horizontalAdvance(opt.text) - QFontMetrics(f).horizontalAdvance(opt.text)) + 4)
        elif ct == CT.CT_MenuItem and isinstance(opt, QStyleOptionMenuItem):
            if opt.menuItemType == QStyleOptionMenuItem.MenuItemType.Separator:
                s.setHeight(24 if opt.text else 9)
            else:
                s.setHeight(max(s.height(), MENU_ROW))
                s.setWidth(s.width() + 16)  # air for the mono shortcut column
        return s

    # -- primitives ----------------------------------------------------------------------------------------------
    @_safe
    def drawPrimitive(self, pe, opt, p, w=None) -> None:
        st = opt.state
        r = QRectF(opt.rect)
        if pe in (PE.PE_PanelButtonCommand, PE.PE_PanelButtonTool, PE.PE_PanelButtonBevel):
            self._button(p, r, st, w)
            return
        if pe == PE.PE_FrameFocusRect:
            return  # focus is the amber ring (LatchMarks, fields), never a dotted box
        if pe == PE.PE_PanelMenu:
            obsidian_bed(p, r.adjusted(0.5, 0.5, -0.5, -0.5), float(G.CUT_SMALL))
            return
        if pe == PE.PE_FrameMenu:
            return  # the bed drew its rim
        if pe == PE.PE_PanelTipLabel:
            obsidian_bed(p, r.adjusted(0.5, 0.5, -0.5, -0.5), 0.0)
            return
        if pe == PE.PE_PanelLineEdit:
            if isinstance(w, QLineEdit) and not w.hasFrame():
                return
            if isinstance(w, QLineEdit) and isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox)):
                return  # the spin box or combo box drew the bed
            field_bed(p, r, bool(st & S.State_HasFocus), bool(st & S.State_Enabled), _dpr(w))
            return
        if pe == PE.PE_FrameLineEdit:
            return
        if pe == PE.PE_IndicatorCheckBox:
            self._check(p, r, st)
            return
        if pe == PE.PE_IndicatorRadioButton:
            self._radio(p, r, st)
            return
        if pe == PE.PE_FrameGroupBox:
            p.save()  # a section is a hairline rule, never a box
            p.setPen(QPen(_c("flat.rule"), 1))
            p.drawLine(r.topLeft() + QPointF(0, 0.5), r.topRight() + QPointF(0, 0.5))
            p.restore()
            return
        if pe in (PE.PE_IndicatorArrowDown, PE.PE_IndicatorArrowRight, PE.PE_IndicatorArrowUp,
                  PE.PE_IndicatorArrowLeft):
            col = _c("text.key" if st & S.State_Enabled else "text.disabled")
            if pe == PE.PE_IndicatorArrowDown:
                chevron(p, r.center(), min(8.0, r.width() * 0.6), True, col)
            elif pe == PE.PE_IndicatorArrowRight:
                chevron(p, r.center(), min(8.0, r.height() * 0.6), False, col)
            else:
                super().drawPrimitive(pe, opt, p, w)
            return
        super().drawPrimitive(pe, opt, p, w)

    def _button(self, p: QPainter, r: QRectF, st, w: QWidget | None) -> None:
        down = bool(st & S.State_Sunken)
        on = bool(st & S.State_On)
        hover = bool(st & S.State_MouseOver) and bool(st & S.State_Enabled)
        name = w.objectName() if w is not None else ""
        flat = name in FLAT or (isinstance(w, QToolButton) and w.autoRaise()) or (
            isinstance(w, QPushButton) and w.isFlat())
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if name == "panelHeader":  # a section header: a quiet band the panel wide (mockup v4)
            s = _snap_rect(r, _dpr(w))
            p.fillRect(s, _c("band.head"))
            if hover:
                p.fillRect(s, _c("flat.hover"))
        elif flat:
            s = _snap_rect(r, _dpr(w))
            if on and not down:
                p.fillRect(s, _c("latch.fill"))
            elif down:
                p.fillRect(s, _c("flat.down"))
            elif hover:
                p.fillRect(s, _c("flat.hover"))
                p.setPen(QPen(_c("flat.hover.edge"), 1))
                p.drawLine(s.bottomLeft(), s.bottomRight())
        else:
            body = r.adjusted(0.5, 0.5 + (1 if down else 0), -0.5, -0.5)
            role = w.property("role") if isinstance(w, QPushButton) and st & S.State_Enabled else None
            if role in ("main", "danger"):  # a pop-up's button that goes ahead, or can't be taken back
                fill = _c(f"button.{role}")
                path = cut_path(body, float(G.CUT_SMALL))
                p.fillPath(path, fill.darker(118) if down else fill.lighter(112) if hover else fill)
                p.setPen(QPen(_c("focus.outline") if st & S.State_HasFocus else fill.lighter(130), 1))
                p.drawPath(path)
                p.restore()
                return
            paint_obsidian(p, body, float(G.CUT_SMALL), down=down, hover=hover, latched=on)
        p.restore()

    def _check(self, p: QPainter, r: QRectF, st) -> None:
        side = min(r.width(), r.height(), 14.0)
        box = QRectF(r.center().x() - side / 2, r.center().y() - side / 2, side, side)
        p.save()
        p.fillRect(box, _c("field.bed"))
        p.setPen(QPen(_c("field.edge" if st & S.State_Enabled else "text.disabled"), 1))
        p.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))
        if st & S.State_On:
            from .glass import latch_square

            latch_square(p, box.adjusted(3, 3, -3, -3))
        elif st & S.State_NoChange:
            p.fillRect(QRectF(box.left() + 3, box.center().y() - 1, box.width() - 6, 2), _c("latch.mark"))
        if st & S.State_HasFocus:
            p.setPen(QPen(_c("focus.ring"), 1.5))
            p.drawRect(box.adjusted(-2, -2, 2, 2))
        p.restore()

    def _radio(self, p: QPainter, r: QRectF, st) -> None:
        side = min(r.width(), r.height(), 14.0)
        c = r.center()
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        diamond = QPainterPath(QPointF(c.x(), c.y() - side / 2))  # a diamond: square, like every Gamma mark
        diamond.lineTo(c.x() + side / 2, c.y())
        diamond.lineTo(c.x(), c.y() + side / 2)
        diamond.lineTo(c.x() - side / 2, c.y())
        diamond.closeSubpath()
        p.fillPath(diamond, _c("field.bed"))
        p.setPen(QPen(_c("field.edge" if st & S.State_Enabled else "text.disabled"), 1))
        p.drawPath(diamond)
        if st & S.State_On:
            p.fillRect(QRectF(c.x() - 3, c.y() - 3, 6, 6), _c("latch.mark"))
        p.restore()

    # -- controls ------------------------------------------------------------------------------------------------
    @_safe
    def drawControl(self, ce, opt, p, w=None) -> None:
        if ce == CE.CE_MenuItem and isinstance(opt, QStyleOptionMenuItem):
            self._menu_item(opt, p, w)
            return
        if ce in (CE.CE_PushButtonLabel, CE.CE_ToolButtonLabel):
            text = getattr(opt, "text", "") or ""
            p.save()
            if text and wants_caps(text, w):
                f = caps_font(p.font() if w is None else w.font())
                p.setFont(f)
                if hasattr(opt, "font"):
                    opt.font = f
            st = opt.state
            if w is not None and w.objectName() == "panelHeader":
                pal = QPalette(opt.palette)  # section headers: the key tone, whether open or shut
                pal.setColor(QPalette.ColorRole.ButtonText, _c("text.key"))
                opt.palette = pal
            elif st & S.State_Enabled and isinstance(w, QPushButton) and (role := w.property("role")) in ("main", "danger"):
                pal = QPalette(opt.palette)
                pal.setColor(QPalette.ColorRole.ButtonText, _c(f"button.{role}.ink"))
                opt.palette = pal
            elif st & S.State_Enabled and st & (S.State_On | S.State_Sunken | S.State_MouseOver):
                pal = QPalette(opt.palette)
                pal.setColor(QPalette.ColorRole.ButtonText, _c("text.value"))
                opt.palette = pal
            super().drawControl(ce, opt, p, w)
            p.restore()
            return
        if ce == CE.CE_TabBarTabShape:
            st = opt.state
            r = QRectF(opt.rect)
            p.save()
            if st & S.State_Selected:
                p.fillRect(r, _c("latch.fill"))
                p.fillRect(QRectF(r.left(), r.bottom() - 1, r.width(), 2), _c("text.value"))
            elif st & S.State_MouseOver:
                p.fillRect(r, _c("flat.hover"))
            p.restore()
            return
        if ce == CE.CE_TabBarTabLabel:
            p.save()
            p.setFont(caps_font(p.font()))
            super().drawControl(ce, opt, p, w)
            p.restore()
            return
        if ce in (CE.CE_ProgressBarGroove,):
            p.fillRect(opt.rect, _c("field.bed"))
            return
        if ce == CE.CE_ProgressBarContents:
            bar = opt
            span = max(1, bar.maximum - bar.minimum)
            frac = (bar.progress - bar.minimum) / span if bar.maximum > bar.minimum else 0.0
            r = QRectF(opt.rect)
            p.fillRect(QRectF(r.left(), r.top(), r.width() * max(0.0, min(1.0, frac)), r.height()),
                       _c("state.cooking"))
            return
        super().drawControl(ce, opt, p, w)

    def _menu_item(self, opt: QStyleOptionMenuItem, p: QPainter, w: QWidget | None) -> None:
        T = QStyleOptionMenuItem.MenuItemType
        r = QRectF(opt.rect)
        st = opt.state
        p.save()
        if opt.menuItemType == T.Separator:
            if opt.text:  # a section: tracked capitals in the tertiary tone over a hairline
                f = caps_font(opt.font)
                f.setPixelSize(max(12, f.pixelSize() - 1))
                p.setFont(f)
                p.setPen(_c("text.tertiary"))
                p.drawText(r.adjusted(10, 0, -10, -4), int(A.AlignLeft | A.AlignBottom), opt.text)
            else:
                p.setPen(QPen(_c("flat.rule"), 1))
                y = round(r.center().y()) + 0.5
                p.drawLine(QPointF(r.left() + 6, y), QPointF(r.right() - 6, y))
            p.restore()
            return
        if opt.menuItemType not in (T.Normal, T.DefaultItem, T.SubMenu):
            p.restore()
            super().drawControl(CE.CE_MenuItem, opt, p, w)
            return
        enabled = bool(st & S.State_Enabled)
        selected = bool(st & S.State_Selected) and enabled
        if selected:  # the row under the pointer: a quiet white wash and a 2 px bar at its leading edge
            p.fillRect(r, _c("accent.soft"))
            p.fillRect(QRectF(r.left(), r.top(), 2, r.height()), _c("text.value"))
        x = r.left() + 10
        icon_w = max(16, opt.maxIconWidth)
        checkable = opt.checkType != QStyleOptionMenuItem.CheckType.NotCheckable
        if checkable:  # a square: amber when on (the latch), an empty field square when off
            box = QRectF(x, r.center().y() - 5, 10, 10)
            if opt.checked:
                from .glass import latch_square

                latch_square(p, box)
            else:
                p.setPen(QPen(_c("field.edge"), 1))
                p.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))
        if not opt.icon.isNull():
            mode = QIconMode(enabled, selected)
            ix = x + (14 if checkable else 0)
            pm = opt.icon.pixmap(QSize(16, 16), _dpr(w), mode)
            p.drawPixmap(QRectF(ix, r.center().y() - 8, 16, 16).toRect(), pm)
        if checkable or opt.maxIconWidth > 0 or not opt.icon.isNull():
            x += max(icon_w, 14) + 8
        label, _, keys = opt.text.partition("\t")
        text_r = QRectF(x, r.top(), r.right() - x - 12, r.height())
        p.setFont(opt.font)
        p.setPen(_c("text.value" if selected else ("text" if enabled else "text.disabled")))
        flags = int(A.AlignLeft | A.AlignVCenter | Qt.TextFlag.TextShowMnemonic)
        if opt.menuItemType == T.SubMenu:
            chevron(p, QPointF(r.right() - 12, r.center().y()), 8.0, False,
                    _c("text.key" if enabled else "text.disabled"))
            text_r.setRight(text_r.right() - 14)
        if keys:
            p.save()
            p.setFont(mono_font(max(12, opt.font.pixelSize() - 2)))
            p.setPen(_c("text.tertiary" if enabled else "text.disabled"))
            p.drawText(text_r, int(A.AlignRight | A.AlignVCenter), keys)
            p.restore()
        p.drawText(text_r, flags, label)
        p.restore()

    # -- complex controls ----------------------------------------------------------------------------------------
    @_safe
    def drawComplexControl(self, cc, opt, p, w=None) -> None:
        if cc == CC.CC_SpinBox:
            field_bed(p, QRectF(opt.rect), bool(opt.state & S.State_HasFocus), bool(opt.state & S.State_Enabled),
                      _dpr(w))
            return
        if cc == CC.CC_ComboBox:
            st = opt.state
            if getattr(opt, "editable", False):
                field_bed(p, QRectF(opt.rect), bool(st & S.State_HasFocus), bool(st & S.State_Enabled), _dpr(w))
            else:  # a pick list reads as a flat button with a chevron, not a field
                r = QRectF(opt.rect)
                field_bed(p, r, bool(st & S.State_HasFocus), bool(st & S.State_Enabled), _dpr(w))
                if st & S.State_MouseOver and st & S.State_Enabled:
                    p.fillRect(r.adjusted(1, 1, -1, -1), _c("flat.hover"))
            arrow = QRectF(self.subControlRect(cc, opt, SC.SC_ComboBoxArrow, w))
            chevron(p, arrow.center(), 8.0, True, _c("text.key" if opt.state & S.State_Enabled else "text.disabled"))
            return
        if cc == CC.CC_ScrollBar and isinstance(opt, QStyleOptionSlider):
            slider = QRectF(self.subControlRect(cc, opt, SC.SC_ScrollBarSlider, w))
            if opt.maximum > opt.minimum and slider.isValid():
                hot = opt.state & S.State_MouseOver or opt.activeSubControls & SC.SC_ScrollBarSlider
                col = _c("field.edge")
                col.setAlphaF(0.85 if hot else 0.5)
                p.fillRect(slider.adjusted(1, 1, -1, -1), col)
            return
        super().drawComplexControl(cc, opt, p, w)

    @_safe
    def subControlRect(self, cc, opt, sc, w=None) -> QRect:
        if cc == CC.CC_SpinBox:
            r = opt.rect
            if sc in (SC.SC_SpinBoxUp, SC.SC_SpinBoxDown):
                return QRect()
            if sc == SC.SC_SpinBoxEditField:
                return r.adjusted(6, 1, -6, -1)
            if sc == SC.SC_SpinBoxFrame:
                return r
        if cc == CC.CC_ComboBox:
            r = opt.rect
            if sc == SC.SC_ComboBoxArrow:
                return QRect(r.right() - 20, r.top(), 20, r.height())
            if sc == SC.SC_ComboBoxEditField:
                return r.adjusted(8, 1, -22, -1)
        if cc == CC.CC_ScrollBar and isinstance(opt, QStyleOptionSlider):
            return self._scroll_rect(opt, sc)
        return super().subControlRect(cc, opt, sc, w)  # ty: ignore[invalid-argument-type]

    @staticmethod
    def _scroll_rect(opt: QStyleOptionSlider, sc) -> QRect:
        r = opt.rect
        horiz = opt.orientation == Qt.Orientation.Horizontal
        length = r.width() if horiz else r.height()
        span = opt.maximum - opt.minimum
        if span <= 0:
            slen = length
        else:
            slen = max(24, int(length * opt.pageStep / max(1, span + opt.pageStep)))
        slen = min(slen, length)
        pos = QStyle.sliderPositionFromValue(opt.minimum, opt.maximum, opt.sliderPosition, length - slen,
                                             opt.upsideDown) if span > 0 else 0

        def part(a: int, n: int) -> QRect:
            return QRect(r.left() + a, r.top(), n, r.height()) if horiz else QRect(r.left(), r.top() + a, r.width(), n)

        if sc == SC.SC_ScrollBarSlider:
            return part(pos, slen)
        if sc == SC.SC_ScrollBarSubPage:
            return part(0, pos)
        if sc == SC.SC_ScrollBarAddPage:
            return part(pos + slen, length - pos - slen)
        if sc == SC.SC_ScrollBarGroove:
            return QRect(r)
        return QRect()

    # -- widgets -------------------------------------------------------------------------------------------------
    def polish(self, arg):  # type: ignore[override]
        if isinstance(arg, QAbstractSpinBox):
            arg.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)  # with arrows, the sheet leaves the number no width
            arg.setAlignment(A.AlignRight | A.AlignVCenter)  # numbers line up on the right (two-tone rows)
            arg.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        elif isinstance(arg, (QComboBox, QToolButton, QPushButton)):
            arg.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
            if arg.objectName() == "panelHeader":  # a section header runs the panel's width (no clipped words)
                from PySide6.QtWidgets import QSizePolicy

                arg.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return super().polish(arg)


def QIconMode(enabled: bool, selected: bool):
    from PySide6.QtGui import QIcon

    if not enabled:
        return QIcon.Mode.Disabled
    return QIcon.Mode.Selected if selected else QIcon.Mode.Normal


def install(app=None) -> GammaStyle | None:
    """Put the Gamma style on the application (Stage); returns it, or None without an application."""
    app = app or QApplication.instance()
    if not isinstance(app, QApplication):
        return None
    cur = app.style()
    if isinstance(cur, GammaStyle):
        return cur
    if app.property("orrunfx_gamma"):
        return None  # already on (behind the stylesheet's wrapper)
    style = GammaStyle()
    app.setStyle(style)
    app.setProperty("orrunfx_gamma", True)  # app.style() is the stylesheet's wrapper once a sheet is set
    return style


def uninstall(app=None) -> None:
    """Back to plain Fusion (Classic and High Contrast keep their stylesheet look)."""
    app = app or QApplication.instance()
    if isinstance(app, QApplication) and app.property("orrunfx_gamma"):
        app.setStyle("Fusion")
        app.setProperty("orrunfx_gamma", False)


_ = (QStyleOption, QStyleOptionComplex)
