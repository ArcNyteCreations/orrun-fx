# SPDX-License-Identifier: GPL-3.0-or-later
"""Fitted-values files: what a fit found, from which data, by what method, kept next to the code that uses it.

One JSON file per fit in ``orrunfx/character/data/fitted``. ``values`` maps a catalogue location
("module:NAME", see ``catalogue.Constant``) to the fitted number. The code keeps its constant (no file read at
run time); ``check`` fails when the two disagree, so a refit has to land in both.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path

from .catalogue import Constant
from .sources import SOURCES

FOLDER = "data/fitted"


@dataclass
class Fitted:
    name: str
    about: str
    sources: list[str]
    method: str
    values: dict[str, float]
    fitted: str = field(default_factory=lambda: date.today().isoformat())
    commit: str = ""
    result: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2) + "\n"

    def save(self, folder: Path) -> Path:
        unknown = [s for s in self.sources if s not in SOURCES]
        if unknown:
            raise ValueError(f"{self.name}: unknown sources {unknown}; add them to fit/sources.py")
        path = Path(folder) / f"{self.name}.json"
        path.write_text(self.to_json(), encoding="utf-8")
        return path


def load_all() -> list[Fitted]:
    root = resources.files("orrunfx.character").joinpath(FOLDER)
    out = []
    for f in sorted(root.iterdir(), key=lambda p: p.name):
        if f.name.endswith(".json"):
            out.append(Fitted(**json.loads(f.read_text(encoding="utf-8"))))
    return out


def check(files: list[Fitted] | None = None, rel: float = 1e-9) -> list[str]:
    """Problems: a fitted value the code no longer holds, or a file naming an unknown source."""
    problems = []
    for f in load_all() if files is None else files:
        problems += [f"{f.name}: unknown source {s!r}" for s in f.sources if s not in SOURCES]
        for where, want in f.values.items():
            try:
                got = Constant(where, "fitted", f.sources[0] if f.sources else "").value()
            except (ImportError, AttributeError, KeyError) as e:
                problems.append(f"{f.name}: {where} not found ({e})")
                continue
            if not math.isclose(float(got), float(want), rel_tol=rel):
                problems.append(f"{f.name}: {where} is {got} in the code but the fit found {want}")
    return problems
