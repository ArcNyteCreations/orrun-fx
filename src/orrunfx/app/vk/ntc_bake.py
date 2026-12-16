# SPDX-License-Identifier: GPL-3.0-or-later
"""A neural texture bake in its own process: ``python -m orrunfx.app --ntcbake <store folder> [settings json]``
(the installed app: ``--ntcbake``; the app's entry activates the components first). Opens the saved U1 store, reads it as the renderer's BrickSet exactly as
Rendered does (``rendered.brickset_from_store``), so the model lands in the neural texture cache under the key the
renderer looks it up by, and bakes it on its own GPU device.

Why a process: SlangPy holds Python's lock while it waits on the GPU, so a bake on a thread of the app would stall
the window for as long as each wait (on a slow GPU, seconds); a process shares nothing with the window.
Prints ``NTC_BAKED {json}`` (the model's scores) and exits 0, or exits 1 with the error on stderr."""

from __future__ import annotations

import json
import sys


def command(folder: str, settings: dict | None = None) -> list[str]:
    """The command line that bakes the store saved at ``folder``."""
    args = [str(folder), json.dumps(settings or {})]
    if getattr(sys, "frozen", False):
        return [sys.executable, "--ntcbake", *args]
    return [sys.executable, "-m", "orrunfx.app", "--ntcbake", *args]  # through the app's entry: components active


def main(argv: list[str]) -> int:
    from .rendered import bake_main  # the renderer is imported only by the promoted modules (test_layering)

    return bake_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
