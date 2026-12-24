# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of the real Story window for a story: python tests/app/story_shots.py FILM.orrstory OUT_FOLDER (no display needed)."""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402


def main(story: str, out: str) -> None:
    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    w.show()
    w.show_story()
    s = w.story_window
    s.resize(1440, 900)

    def shot(name: str) -> None:
        end = time.time() + 30
        while time.time() < end and not s.painter.idle or time.time() < end - 29.5:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        s.grab().save(str(Path(out) / f"{name}.png"))

    Path(out).mkdir(parents=True, exist_ok=True)
    shot("1-empty")
    s.open(story)
    shot("2-story")
    s.pick(s.now.cards[1]["id"])
    shot("3-shot")
    if s.now.texts:
        s.pick(s.now.texts[0]["id"])
        shot("4-text")
    w.close()


if __name__ == "__main__":
    main(*sys.argv[1:3])
