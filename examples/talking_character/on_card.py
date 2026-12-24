# SPDX-License-Identifier: GPL-3.0-or-later
"""The clip's look check on a project PC's graphics card: pictures across the clip with one graphics device, then one in soft
light. Run it with the slang-render workflow (``cmd=examples/talking_character/on_card.py``, ``app=true``); it leaves them in
``slang-out/``."""

import sys
from pathlib import Path

from orrunfx.audio.voice import lipsync
from orrunfx.components import manifest, store

for c in manifest.load():
    if (c.id == "audio2face" and not lipsync.available()) or c.id == "oidn":
        store.install(c)
store.activate()
sys.path.insert(0, str(Path(__file__).parent))
import clip

out = str(Path("slang-out").resolve())
for more in (["--stills", "0,70,100-103"], ["--stills", "110", "--light", "overcast"]):
    sys.argv = ["clip.py", out, "--spp", "32", *more]
    clip.main()
