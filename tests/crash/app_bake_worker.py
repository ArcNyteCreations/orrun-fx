# SPDX-License-Identifier: GPL-3.0-or-later
"""Child process for the kill test (test_kill_app_mid_bake.py): the real app window, offscreen, with autosave on,
baking a shot until the test kills it and its bake process.

    python app_bake_worker.py <autosave folder> <ready file> <end frame>    (ORRUNFX_KILL_DEVICE: cpu or cuda:0)

<ready file> gets "<frame> <bake pid>" each time the bake reports a frame. On a machine short of
memory (other test workers hold several GB each) the bake's memory guard stops it after a checkpoint: it bakes again,
as a user would, and carries on. Any other end goes to <ready file>.ended, so the test can name the reason at once.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    folder, ready, end = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=end)
    w.autocook_btn.setChecked(False)
    w.start_autosave(folder)
    w.load_preset("fluid_tank_gate", spacing=0.1, device=os.environ.get("ORRUNFX_KILL_DEVICE", "cpu"))

    def report(name, done, total, message):
        proc = w.engine._bake_proc
        if name == "bake" and proc is not None:
            tmp = ready.with_suffix(".part")
            tmp.write_text(f"{done} {proc.pid}")
            tmp.replace(ready)

    def ended(name, result):
        if name != "bake":
            return
        if result["status"] == "stopped":
            QTimer.singleShot(500, w, start)  # on the window's thread: this runs on the worker's
        else:
            ready.with_suffix(".ended").write_text(str(result))

    w.worker.progressed.connect(report)
    w.worker.commandDone.connect(ended)

    def start():
        if w.busy:
            QTimer.singleShot(50, start)
            return
        w.bake(end)

    QTimer.singleShot(50, start)
    app.exec()


if __name__ == "__main__":
    main()
