# SPDX-License-Identifier: GPL-3.0-or-later
"""The Qt style of the Stage theme: one painter for every stock Qt control (Arc, 2026-12-27: neutral grays, boxed groups,
drag sliders with a number that can be typed).

The stylesheet keeps only colours, fonts and spacing (theme.strip_painted); this proxy over Fusion paints the controls:

- buttons: a flat gray face with small round corners; icon buttons, menus and tabs have none until hovered; what is on
  has an amber edge and a warm fill
- fields: a dark bed with a fine edge, amber while they have the keyboard; a number field with a usual range has a slider
  in front of it (slider_field.py)
- menus and tooltips: one flat gray; section names in the tertiary tone, shortcuts at the right
- check boxes: amber with a dark tick; radio buttons: round

Colours always come from theme.TOKENS at paint time, so Light and custom themes reach every control.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QProxyStyle,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleFactory,
    QStyleOption,
    QStyleOptionComplex,
    QStyleOptionMenuItem,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)

from ..theme import MIN_TARGET, TOKENS
from ..slider_field import KNOB, fraction, knob_x, shown_range, slider, split
from .paint import colour, paint_button, paint_latch, round_path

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


def snap(x: float, dpr: float) -> float:
    """A line position in logical px on the device pixel grid (crisp 1 px lines)."""
    return round(x * dpr) / dpr


def _c(key: str) -> QColor:
    return colour(str(TOKENS[key]))


def mono_font(size: int) -> QFont:
    f = QFont()
    fams = [x.strip().strip("'") for x in str(TOKENS["font.readout"]).split(",")]
    f.setFamilies([x for x in fams if x != "monospace"] + ["DejaVu Sans Mono"])
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(max(12, size))
    return f


def _snap_rect(r: QRectF, dpr: float) -> QRectF:
    """A 1 px outline's rectangle with its lines on device pixel centres."""
    h = 0.5 / dpr
    return QRectF(snap(r.left(), dpr) + h, snap(r.top(), dpr) + h,
                  snap(r.width(), dpr) - 2 * h, snap(r.height(), dpr) - 2 * h)


def _dpr(w: QWidget | None) -> float:
    return float(w.devicePixelRatioF()) if w is not None else 1.0


def pop_up_bed(p: QPainter, r: QRectF, radius: float) -> QPainterPath:
    """A menu or tooltip body."""
    path = round_path(r, radius)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.fillPath(path, _c("bg.header"))
    p.setPen(QPen(_c("panel.edge"), 1.0))
    p.drawPath(path)
    p.restore()
    return path


def field_bed(p: QPainter, r: QRectF, focused: bool, enabled: bool = True, dpr: float = 1.0, hover: bool = False) -> None:
    """A field you type in: a dark bed with a fine edge, lighter under the pointer and amber while it has the keys."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    path = round_path(_snap_rect(r, dpr), float(TOKENS["radius"]))
    bed, edge = _c("field.bed"), _c("focus.ring" if focused else "field.edge" if hover and enabled else "field.line")
    if not enabled:
        bed.setAlphaF(bed.alphaF() * 0.5)
        edge.setAlphaF(edge.alphaF() * 0.5)
    p.fillPath(path, bed)
    p.setPen(QPen(edge, 1.5 if focused else 1.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.restore()


def slider_track(p: QPainter, r: QRectF, part: float, enabled: bool = True, hot: bool = False, zero: float = 0.0) -> None:
    """A drag slider in ``r``: a thin round groove, filled from ``zero`` to the round knob at ``part`` (both 0..1)."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if not enabled:
        p.setOpacity(0.4)
    y, x, x0 = r.center().y(), knob_x(r, part), knob_x(r, zero)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_c("slider.track"))
    p.drawRoundedRect(QRectF(r.left(), y - 2, r.width(), 4), 2, 2)
    p.setBrush(_c("slider.fill"))
    a, b = (r.left() if zero <= 0.0 else min(x, x0)), max(x, x0)
    p.drawRoundedRect(QRectF(a, y - 2, max(0.0, b - a), 4), 2, 2)
    p.setBrush(_c("focus.outline" if hot else "slider.knob"))
    p.setPen(QPen(_c("slider.knob.edge"), 1.0))
    p.drawEllipse(QPointF(x, y), KNOB + (0.5 if hot else 0.0), KNOB + (0.5 if hot else 0.0))
    p.restore()


def check_box(p: QPainter, box: QRectF, on: bool, partly: bool = False, enabled: bool = True, focused: bool = False) -> None:
    """A check box: amber with a dark tick when it is on."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if not enabled:
        p.setOpacity(0.45)
    b = box.adjusted(0.5, 0.5, -0.5, -0.5)
    path = round_path(b, 3.0)
    p.fillPath(path, _c("latch.mark" if on or partly else "field.bed"))
    p.setPen(QPen(_c("latch.mark" if on or partly else "field.edge"), 1))
    p.drawPath(path)
    p.setPen(QPen(_c("button.main.ink"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    w, h = b.width(), b.height()
    if on:
        tick = QPainterPath(QPointF(b.left() + w * 0.24, b.top() + h * 0.54))
        tick.lineTo(b.left() + w * 0.43, b.top() + h * 0.73)
        tick.lineTo(b.left() + w * 0.77, b.top() + h * 0.29)
        p.drawPath(tick)
    elif partly:
        p.drawLine(QPointF(b.left() + w * 0.25, b.center().y()), QPointF(b.right() - w * 0.25, b.center().y()))
    if focused:
        p.setPen(QPen(_c("focus.ring"), 1.5))
        p.drawPath(round_path(box.adjusted(-2, -2, 2, 2), 4.0))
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
        if ct == CT.CT_MenuItem and isinstance(opt, QStyleOptionMenuItem):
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
            return  # focus is the amber ring (FocusMarks, fields), never a dotted box
        if pe == PE.PE_PanelMenu:
            pop_up_bed(p, r.adjusted(0.5, 0.5, -0.5, -0.5), float(TOKENS["radius.area"]))
            return
        if pe == PE.PE_FrameMenu:
            return  # the bed drew its rim
        if pe == PE.PE_PanelTipLabel:
            pop_up_bed(p, r.adjusted(0.5, 0.5, -0.5, -0.5), 0.0)
            return
        if pe == PE.PE_PanelLineEdit:
            if isinstance(w, QLineEdit) and not w.hasFrame():
                return
            if isinstance(w, QLineEdit) and isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox)):
                return  # the spin box or combo box drew the bed
            field_bed(p, r, bool(st & S.State_HasFocus), bool(st & S.State_Enabled), _dpr(w), bool(st & S.State_MouseOver))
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
        if name == "panelHeader":  # the title of a group: words on its box, lit under the pointer
            if hover:
                p.fillPath(round_path(r, float(TOKENS["radius"])), _c("flat.hover"))
        elif flat:
            face = round_path(_snap_rect(r, _dpr(w)), float(TOKENS["radius"]))
            if on and not down:
                paint_latch(p, face, r)
            elif down or hover:
                p.fillPath(face, _c("flat.down" if down else "flat.hover"))
        else:
            body = r.adjusted(0.5, 0.5 + (1 if down else 0), -0.5, -0.5)
            role = w.property("role") if isinstance(w, QPushButton) and st & S.State_Enabled else None
            if role in ("main", "danger"):  # a pop-up's button that goes ahead, or can't be taken back
                fill = _c(f"button.{role}")
                path = round_path(body, float(TOKENS["radius"]))
                p.fillPath(path, fill.darker(118) if down else fill.lighter(112) if hover else fill)
                p.setPen(QPen(_c("focus.outline") if st & S.State_HasFocus else fill.lighter(130), 1))
                p.drawPath(path)
                p.restore()
                return
            paint_button(p, body, float(TOKENS["radius"]), down=down, hover=hover, latched=on)
        p.restore()

    def _check(self, p: QPainter, r: QRectF, st) -> None:
        side = min(r.width(), r.height(), 14.0)
        check_box(p, QRectF(r.center().x() - side / 2, r.center().y() - side / 2, side, side), bool(st & S.State_On),
                  bool(st & S.State_NoChange), bool(st & S.State_Enabled), bool(st & S.State_HasFocus))

    def _radio(self, p: QPainter, r: QRectF, st) -> None:
        half = min(r.width(), r.height(), 14.0) / 2 - 0.5
        on, enabled = bool(st & S.State_On), bool(st & S.State_Enabled)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not enabled:
            p.setOpacity(0.45)
        p.setBrush(_c("latch.mark" if on else "field.bed"))
        p.setPen(QPen(_c("focus.ring" if st & S.State_HasFocus else "latch.mark" if on else "field.edge"), 1))
        p.drawEllipse(r.center(), half, half)
        if on:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_c("button.main.ink"))
            p.drawEllipse(r.center(), 2.5, 2.5)
        p.restore()

    # -- controls ------------------------------------------------------------------------------------------------
    @_safe
    def drawControl(self, ce, opt, p, w=None) -> None:
        if ce == CE.CE_MenuItem and isinstance(opt, QStyleOptionMenuItem):
            self._menu_item(opt, p, w)
            return
        if ce in (CE.CE_PushButtonLabel, CE.CE_ToolButtonLabel):
            p.save()
            st = opt.state
            if w is not None and w.objectName() == "panelHeader":
                pal = QPalette(opt.palette)  # section headers: the key tone, whether open or shut
                pal.setColor(QPalette.ColorRole.ButtonText, _c("text.value"))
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
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            face = round_path(r.adjusted(1, 1, -1, -1), float(TOKENS["radius"]))
            if st & S.State_Selected:
                paint_latch(p, face, r)
            elif st & S.State_MouseOver:
                p.fillPath(face, _c("flat.hover"))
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
            if opt.text:  # a section: its name in the tertiary tone
                f = QFont(opt.font)
                f.setWeight(QFont.Weight.DemiBold)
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
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.fillPath(round_path(r, float(TOKENS["radius"])), _c("bg.button"))
        x = r.left() + 10
        icon_w = max(16, opt.maxIconWidth)
        checkable = opt.checkType != QStyleOptionMenuItem.CheckType.NotCheckable
        if checkable:  # a square: amber when on (the latch), an empty field square when off
            check_box(p, QRectF(x, r.center().y() - 6, 12, 12), bool(opt.checked), enabled=enabled)
        elif not opt.icon.isNull():  # one mark a row, as in Blender: a box to tick stands where the icon would
            mode = QIconMode(enabled, selected)
            pm = opt.icon.pixmap(QSize(16, 16), _dpr(w), mode)
            p.drawPixmap(QRectF(x, r.center().y() - 8, 16, 16).toRect(), pm)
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
            on, hot = bool(opt.state & S.State_Enabled), bool(opt.state & S.State_MouseOver)
            parts = split(opt.rect, w)
            if parts is not None:
                lo, hi = shown_range(w) or (0.0, 1.0)
                slider_track(p, QRectF(parts[0]), fraction(w), on, bool(getattr(w, "dragging", False)), -lo / (hi - lo) if lo < 0.0 < hi else 0.0)
            field_bed(p, QRectF(opt.rect if parts is None else parts[1]), bool(opt.state & S.State_HasFocus) and not getattr(w, "dragging", False), on, _dpr(w), hot)
            return
        if cc == CC.CC_ComboBox:
            st = opt.state
            if getattr(opt, "editable", False):
                field_bed(p, QRectF(opt.rect), bool(st & S.State_HasFocus), bool(st & S.State_Enabled), _dpr(w))
            else:  # a pick list reads as a flat button with a chevron, not a field
                r = QRectF(opt.rect)
                field_bed(p, r, bool(st & S.State_HasFocus), bool(st & S.State_Enabled), _dpr(w), bool(st & S.State_MouseOver))
                if st & S.State_MouseOver and st & S.State_Enabled:
                    p.fillRect(r.adjusted(1, 1, -1, -1), _c("flat.hover"))
            arrow = QRectF(self.subControlRect(cc, opt, SC.SC_ComboBoxArrow, w))
            chevron(p, arrow.center(), 8.0, True, _c("text.key" if opt.state & S.State_Enabled else "text.disabled"))
            return
        if cc == CC.CC_Slider and isinstance(opt, QStyleOptionSlider) and opt.orientation == Qt.Orientation.Horizontal:
            part = QStyle.sliderPositionFromValue(opt.minimum, opt.maximum, opt.sliderPosition, 10000, opt.upsideDown) / 10000
            zero = -opt.minimum / (opt.maximum - opt.minimum) if opt.minimum < 0 < opt.maximum else 0.0
            slider_track(p, QRectF(opt.rect), part, bool(opt.state & S.State_Enabled), bool(opt.state & S.State_Sunken), zero)
            return
        if cc == CC.CC_ScrollBar and isinstance(opt, QStyleOptionSlider):
            slider = QRectF(self.subControlRect(cc, opt, SC.SC_ScrollBarSlider, w))
            if opt.maximum > opt.minimum and slider.isValid():
                hot = opt.state & S.State_MouseOver or opt.activeSubControls & SC.SC_ScrollBarSlider
                col = _c("field.edge")
                col.setAlphaF(0.85 if hot else 0.5)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.fillPath(round_path(slider.adjusted(1, 1, -1, -1), 3.0), col)
            return
        super().drawComplexControl(cc, opt, p, w)

    @_safe
    def subControlRect(self, cc, opt, sc, w=None) -> QRect:
        if cc == CC.CC_SpinBox:
            r = opt.rect
            if sc in (SC.SC_SpinBoxUp, SC.SC_SpinBoxDown):
                return QRect()
            if sc == SC.SC_SpinBoxEditField:
                parts = split(r, w)
                return (r if parts is None else parts[1]).adjusted(6, 1, -6, -1)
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
            if isinstance(arg, (QSpinBox, QDoubleSpinBox)) and shown_range(arg) is None and arg.property("plain") is None:
                lo, hi = arg.minimum(), arg.maximum()
                if (lo, hi) in ((0.0, 1.0), (0.0, 100.0)) and (hi == 1.0 and isinstance(arg, QDoubleSpinBox) or arg.suffix().strip() == "%"):
                    slider(arg, lo, hi)  # a share of something is dragged, as Blender's are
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
