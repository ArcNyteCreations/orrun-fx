# SPDX-License-Identifier: GPL-3.0-or-later
"""Data-fitted characters (docs/plans/data-fitted-humans.md, phase D0): fit look and shape values to measured
data instead of tuning them by eye, and hold each with a CPU gate.

* ``optimize``: bounded parameters, least squares or CMA-ES;
* ``sources``: every measured source, its licence and use;
* ``catalogue``: every character look constant with its status (fitted, measured, literature, judged, unfitted);
* ``fitted``: fitted-values files with provenance, checked against the code;
* ``gates``: the CPU gates; ``python -m orrunfx.character.fit`` prints the board (docs/characters/FITTING.md).
"""

from .optimize import FitResult, Param, fit

__all__ = ["FitResult", "Param", "fit"]
