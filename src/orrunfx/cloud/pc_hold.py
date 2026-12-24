# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps automatic runs off the owner's PC (Obelisk) while an open issue carries the label ``pc-in-use``.

Arc uses that PC. Opening such an issue holds it back at once, for the nightly (orrunfx.cloud.nightly) and for every
workflow that asks ``orrunfx.cloud.runpod pick`` for a machine; closing the issue frees it. No commit is needed. A run
that names Obelisk by hand (``target=obelisk``) is a person's or a thread's own choice and is not stopped here.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable

LABEL = "pc-in-use"


def _get(url: str, token: str) -> list:
    head = {"Accept": "application/vnd.github+json", **({"Authorization": f"Bearer {token}"} if token else {})}
    with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=20) as r:
        return json.loads(r.read())


def on_hold(repo: str, token: str = "", get: Callable[[str, str], list] = _get,
            sleep: Callable[[float], None] = time.sleep) -> bool:  # fmt: skip
    """True while an open issue has the label. When GitHub doesn't answer three times, True: a skipped run costs less
    than taking the PC from under someone."""
    url = f"https://api.github.com/repos/{repo}/issues?state=open&labels={LABEL}&per_page=1"
    for wait in (5, 20, 0):
        try:
            return bool(get(url, token))
        except (OSError, ValueError, urllib.error.URLError):
            sleep(wait)
    return True
