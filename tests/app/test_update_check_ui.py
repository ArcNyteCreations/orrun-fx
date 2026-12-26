# SPDX-License-Identifier: GPL-3.0-or-later
"""Help > Check for Updates (docs/RELEASES.md): asks on the user's channel off the UI thread, shows the answer."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from orrunfx.app.stage.dialogs import Message
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx import updates as U  # noqa: E402
from orrunfx.app import prefs as P  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_check_for_updates(app, monkeypatch, tmp_path):
    from orrunfx.app.main_window import MainWindow

    asked = []

    def fake_check(channel=None, fetch=None):
        asked.append(channel)
        newer = U.Release(U.Version.parse("99.0.0-rc.1"), "v99.0.0-rc.1", "https://example.invalid/r")
        return U.Result(channel, "0.1.0-rc.1", newer)

    monkeypatch.setattr(U, "check", fake_check)
    prefs = P.Preferences(tmp_path / "prefs.json")
    w = MainWindow(end_frame=24, prefs=prefs)
    try:
        assert w.act_check_updates in next(b.menu() for b in w.top_menus if b.text() == "Help").actions()
        w.act_check_updates.trigger()  # "auto" on a pre-release build = preview
        wait_until(lambda: [b for b in w.findChildren(Message) if b.isVisible()], 10, pump=app.processEvents)
        box = next(b for b in w.findChildren(Message) if b.isVisible())
        assert asked == ["preview"] and "99.0.0-rc.1" in box.words.text() and "example.invalid/r" in box.words.text()
        box.close()
        prefs.set("updates.channel", "stable")
        w.check_updates()
        wait_until(lambda: len(asked) == 2, 10, pump=app.processEvents)
        assert asked[1] == "stable"
        prefs.set("updates.channel", "off")
        w.check_updates(manual=False)  # the start-up check stays quiet when the channel is off
        app.processEvents()
        assert len(asked) == 2
        w._update_checked(U.Result("preview", "0.1.0-rc.1", fake_check("preview").newer), False)
        assert "99.0.0-rc.1" in w.notice_label.text()
        for b in w.findChildren(Message):
            b.close()
        w._update_checked(U.Result("preview", "0.1.0-rc.1", error="URLError: <urlopen error offline>"), True)
        box = next(b for b in w.findChildren(Message) if b.isVisible())
        assert "&lt;urlopen error offline&gt;" in box.words.text()  # the reason shows; Qt would hide it as a tag
        box.close()
    finally:
        w.close()
