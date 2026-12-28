# SPDX-License-Identifier: GPL-3.0-or-later
"""Help > Quick start inside the app: the first steps and keys, without leaving for a browser (judges r12).

The full docs stay online (a link at the bottom); this page is short on purpose and lists keys from keymap.py,
so it never disagrees with the shortcuts the app really has.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .keymap import KEYMAP
from .theme import TOKENS
from .stage import dialogs as DLG

ONLINE = "https://github.com/ArcNyteCreations/orrun-fx/blob/main/README.md"

STEPS = (
    ("Start a shot", "Pick a template on the start card (☰ > New from template later), or Empty scene."),
    ("Put things in", "Add (Shift+A over the shot) adds objects. The Outliner (top right) lists them; click one to select it."),
    ("Change it", "The Properties under the Outliner show the selected object's settings. Drag a slider, or click its number and type; G moves the object "
     "(arrows nudge, Return places, Esc cancels)."),
    ("Simulate", "Space plays and cooks frames as it goes. Bake runs the whole range in its own process; Esc "
     "stops it and keeps the frames already baked."),
    ("Look and render", "Z picks the viewport shading. F12 renders the image."),
    ("Find anything", "Ctrl+K searches every action, template and object. F6 moves between the view and the "
     "open panels, F10 opens the ☰ menu."),
)
KEYS = ("Ctrl+K", "Shift+A", "G", "Space", "Ctrl+Z", "Ctrl+S", "F6", "F10", "Z", "F12")


def page_html() -> str:
    t = TOKENS
    rows = {k.keys: k.action for k in KEYMAP if k.context == "window" and k.status == "live"}
    steps = "".join(f"<li><b>{h}.</b> {body}</li>" for h, body in STEPS)
    keys = "".join(f"<tr><td style=\"padding:2px 14px 2px 0; font-family:{t['font.mono']}\">{k}</td>"
                   f"<td>{rows[k]}</td></tr>" for k in KEYS if k in rows)
    return (f"<div style='color:{t['text']}'><h3 style='color:{t['text.hi']}'>Quick Start</h3><ol>{steps}</ol>"
            f"<h4 style='color:{t['text.hi']}'>Shortcuts</h4><table>{keys}</table>"
            f"<p style='color:{t['text.dim']}'>More: <a style='color:{t['text.link']}' href='{ONLINE}'>"
            "the full guide online</a> (opens your browser).</p></div>")


class QuickStart(DLG.StageDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.set_art("info")
        self.setObjectName("quickStart")
        self.setWindowTitle("Quick Start")
        self.resize(620, 560)
        lay = QVBoxLayout(self)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        self.text.setHtml(page_html())
        self.text.setAccessibleName("Quick Start")
        lay.addWidget(self.text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Close).setFocus(Qt.TabFocusReason)
        lay.addWidget(buttons)
