# SPDX-License-Identifier: GPL-3.0-or-later
"""The Render page's filter finds a setting however deep the box is that holds it."""

from PySide6.QtWidgets import QApplication

from orrunfx.app.option_form import OptionForm
from orrunfx.core import render_options as RO


def test_a_setting_two_boxes_deep_is_found():
    _app = QApplication.instance() or QApplication([])
    f = OptionForm(RO.OPTIONS, {}, inside=RO.INSIDE)
    f.filter.setText("prefilter")
    boxes = f._around("Denoise")  # noqa: SLF001
    assert boxes == ["Denoise", "Render Sampling", "Sampling"]
    assert all(not f.boxes[b].isHidden() for b in boxes) and not f.rows["denoise_prefilter"].isHidden()
    assert f.boxes["Film"].isHidden()
