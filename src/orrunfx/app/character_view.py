# SPDX-License-Identifier: GPL-3.0-or-later
"""Moved to ``orrunfx.core.character_view`` (no Qt in it; headless renders and the sim process read it too). This name stays
an alias of that module, so existing imports and tests keep working."""

import sys

from ..core import character_view as _moved
from ..core.character_view import *  # noqa: F403 - the names, for type checkers (the module itself is the alias below)

sys.modules[__name__] = _moved
