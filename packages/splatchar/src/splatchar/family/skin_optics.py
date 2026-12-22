# SPDX-License-Identifier: GPL-3.0-or-later
"""Moved to ``orrunfx.character.skin_optics`` (splatchar is being retired). This name is the same module object, so
old imports and monkeypatches keep working; new code imports the new name."""

import sys

from orrunfx.character import skin_optics as _moved

sys.modules[__name__] = _moved
