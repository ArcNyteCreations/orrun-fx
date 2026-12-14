# SPDX-License-Identifier: GPL-3.0-or-later
"""The two typefaces of the Gamma look: Rajdhani (labels, buttons, headings) and JetBrains Mono (numbers).

Both are SIL Open Font Licence 1.1 and come as components (components.toml ``font-rajdhani`` and
``font-jetbrains-mono``, shipped inside the installer). At start-up ``components.activate()`` points
ORRUNFX_FONT_RAJDHANI and ORRUNFX_FONT_JETBRAINS_MONO at their folders; ``load()`` adds every .ttf there to
Qt. A missing font is not an error: the theme's family lists fall back to the system's fonts.
"""

from __future__ import annotations

import os
from pathlib import Path

FONTS = {  # component id: the variable components.activate() sets to its folder
    "font-rajdhani": "ORRUNFX_FONT_RAJDHANI",
    "font-jetbrains-mono": "ORRUNFX_FONT_JETBRAINS_MONO",
}

_loaded: dict[str, list[str]] = {}


def folders() -> list[Path]:
    """The folders that hold the app's fonts: from the variables, else from the components store."""
    out = []
    for cid, var in FONTS.items():
        d = os.environ.get(var)
        if not d:
            try:
                from ..components import manifest, store

                c = next((c for c in manifest.load() if c.id == cid), None)
                st = store.status(c) if c is not None else None
                d = st.dest if st is not None and st.installed else None
            except Exception:  # noqa: BLE001 - fonts are never worth a failed start
                d = None
        if d and Path(d).is_dir():
            out.append(Path(d))
    return out


def load(dirs: list[Path] | None = None) -> list[str]:
    """Add the fonts in dirs (default: folders()) to the running Qt application; the families now available.
    Each file is added once per run."""
    from PySide6.QtGui import QFontDatabase

    families: list[str] = []
    for d in folders() if dirs is None else dirs:
        for f in sorted(Path(d).rglob("*.ttf")):
            key = str(f.resolve())
            if key not in _loaded:
                fid = QFontDatabase.addApplicationFont(key)
                _loaded[key] = list(QFontDatabase.applicationFontFamilies(fid)) if fid >= 0 else []
            families += [x for x in _loaded[key] if x not in families]
    return families
