# SPDX-License-Identifier: GPL-3.0-or-later
"""The plate, wall and fissure of destruction_shots.py (H1, H2 of docs/plans/destruction-film.md): the slang-render workflow's cmd takes a
file and no arguments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from destruction_shots import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(Path("slang-out"), ["plate", "wall", "fissure"]))
