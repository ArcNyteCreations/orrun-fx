# SPDX-License-Identifier: GPL-3.0-or-later
"""The Vulkan viewport draws the Stage's panels, Qt widgets over a native canvas (vk/chrome.py, vk/pictures.py), and its labels
with GPU text (vk/text.py). Runs on lavapipe (software Vulkan) in CI; the 4090 gate times it."""

import numpy as np
import pytest

pytest.importorskip("slangpy")
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout  # noqa: E402

from orrunfx.app.theme import TOKENS  # noqa: E402


@pytest.fixture(scope="module")
def vk_app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    return app


def _rgb(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
    return a[:, : img.width() * 3].reshape(img.height(), img.width(), 3).astype(int)


def _settle(app, n: int = 6) -> None:
    for _ in range(n):
        app.processEvents()


def _panel(vk_app):
    from orrunfx.app.stage.components import PanelFrame
    from orrunfx.app.vk.viewport import VulkanViewport

    vp = VulkanViewport()
    vp.resize(400, 300)
    vp.show()
    f = PanelFrame(vp)
    f.setGeometry(40, 40, 240, 180)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 14, 14, 14)
    lab = QLabel("Density 1.25")
    lab.setStyleSheet("color: #e6eaf0")
    lay.addWidget(lab)
    inner = PanelFrame(f)
    inner.setMinimumHeight(70)
    lay.addWidget(inner)
    btn = QPushButton("Bake", inner)
    btn.move(14, 16)
    f.show()
    _settle(vk_app)
    return vp, f, lab, btn


def test_stage_panels_and_their_widgets_are_drawn_in_the_frame(vk_app):
    """A panel over the view is drawn into the frame with its words and buttons, opaque and where it lies; an idle view
    captures nothing again, a change captures that panel once."""
    vp, f, lab, _btn = _panel(vk_app)
    bare, got = _rgb(vp.render_to_image()), _rgb(vp.render_to_image(chrome=True))
    assert vp._pictures.last["pictures"] == 1 and vp._pictures.last["picture_px"] >= 240 * 180
    want = QColor(TOKENS["bg.panel"])
    assert np.abs(got[42:50, 60:260] - [want.red(), want.green(), want.blue()]).max() <= 1  # the panel's own gray, whatever is behind
    same = np.abs(got - bare).sum(-1) == 0
    assert same[230:, :].all() and same[:, 290:].all() and same[:30].all()  # and nothing outside it
    assert (got[45:120, 50:200].max(-1) > 170).sum() > 20  # the label's light words
    before = vp.chrome.captures
    _settle(vk_app, 10)
    assert vp.chrome.captures == before  # idle: nothing captured again
    lab.setText("Density 2.50")
    _settle(vk_app)
    assert vp.chrome.captures == before + 1
    vp.close()


def test_a_repaint_is_a_change_only_when_the_picture_changed(vk_app):
    """The canvas's own readback pass repaints every child, and a mode's overlay repaints after each frame: an
    unchanged picture asks for no frame (no idle loop), a changed one is captured (the view-mode leg kept showing
    Lit)."""
    vp, f, lab, _btn = _panel(vk_app)
    vp.render_to_image(chrome=True)
    _settle(vk_app, 10)
    before = vp.chrome.captures
    f.repaint()  # nothing changed
    _settle(vk_app)
    assert vp.chrome.captures == before
    lab.setText("Density 9.99 up")  # longer: without fonts (Windows, offscreen) every letter is the same box
    lab.repaint()
    _settle(vk_app)
    assert vp.chrome.captures == before + 1
    vp.close()


def test_a_child_sent_to_the_back_stays_over_the_native_surface(vk_app):
    """Qt never repaints a widget stacked under the native surface, so a mode's overlay that sends itself under the
    panels showed nothing the user drew (the knife's points and line)."""
    vp, f, _lab, _btn = _panel(vk_app)
    f.lower()
    assert vp.children().index(vp._native) < vp.children().index(f)
    assert not f.visibleRegion().isEmpty()
    vp.close()


def test_widgets_on_the_panels_stay_real_qt_widgets(vk_app):
    """Clicks, focus and screen readers reach the real widgets: the native surface lets the mouse through and sits
    under them."""
    from PySide6.QtGui import QAccessible
    from PySide6.QtTest import QTest

    vp, _f, _lab, btn = _panel(vk_app)
    assert vp._native.testAttribute(Qt.WA_TransparentForMouseEvents)
    assert vp.childAt(btn.mapTo(vp, btn.rect().center())) is btn
    hits = []
    btn.clicked.connect(lambda: hits.append(1))
    QTest.mouseClick(btn, Qt.LeftButton)
    assert hits == [1]
    acc = QAccessible.queryAccessibleInterface(btn)
    assert acc is not None and acc.text(QAccessible.Name) == "Bake"
    vp.close()


def _qt_text(w, h, draw) -> np.ndarray:
    img = QImage(w, h, QImage.Format_RGBA8888)
    img.fill(QColor(40, 44, 52))
    p = QPainter(img)
    draw(p)
    p.end()
    return np.frombuffer(img.constBits(), np.uint8).reshape(h, w, 4)[..., :3].astype(int)


def _gpu_text(w, h, draw) -> np.ndarray:
    import slangpy as spy

    from orrunfx.app.vk.surface import render_device
    from orrunfx.app.vk.text import GpuText, TextPainter

    _, dev = render_device()
    bg = np.zeros((h, w, 4), np.uint8)
    bg[...] = (40, 44, 52, 255)
    U = spy.TextureUsage
    tex = dev.create_texture(format=spy.Format.rgba8_unorm, width=w, height=h, data=bg,
                             usage=U.render_target | U.shader_resource | U.copy_source)
    tp = TextPainter()
    draw(tp)
    enc = dev.create_command_encoder()
    GpuText(dev).draw(enc, tex, tp)
    dev.submit_command_buffer(enc.finish())
    dev.wait()
    return tex.to_numpy().reshape(h, w, 4)[..., :3].astype(int)


def test_gpu_text_matches_qt_at_small_sizes_and_stays_sharp_large(vk_app):
    """Small text: Qt's own hinted glyphs at whole device pixels (close to QPainter's own drawing); large text:
    the SDF atlas, the same letters (coverage overlap with QPainter's)."""
    small = QFont()
    small.setPixelSize(13)
    big = QFont()
    big.setPixelSize(40)

    def words(p, f=small, text="Shader Check: Gold, Metal 1.25 m"):
        p.setFont(f)
        p.setPen(QColor("#e6eaf0"))
        p.drawText(QRectF(6, 4, 380, 60), Qt.AlignLeft | Qt.AlignTop, text)

    a, b = _qt_text(400, 64, words), _gpu_text(400, 64, words)
    assert np.abs(a - b).mean() < 4.0
    ink_a, ink_b = a.max(-1) > 120, b.max(-1) > 120
    assert (ink_a & ink_b).sum() / max(1, (ink_a | ink_b).sum()) > 0.6

    def large(p):
        words(p, big, "Big 42")

    a, b = _qt_text(240, 64, large), _gpu_text(240, 64, large)
    ink_a, ink_b = a.max(-1) > 135, b.max(-1) > 135
    assert (ink_a & ink_b).sum() / max(1, (ink_a | ink_b).sum()) > 0.75

    def turned(p):
        p.setFont(small)
        p.setPen(QColor("#e6eaf0"))
        p.drawTextRotated(QPointF(20, 100), -30.0, "rotated label")

    c = _gpu_text(200, 120, turned)
    ys, xs = np.nonzero(c.max(-1) > 120)
    assert len(xs) > 50 and np.corrcoef(xs, ys)[0, 1] < -0.5  # the words run up and to the right
