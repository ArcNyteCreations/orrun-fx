"""numpy names that changed between numpy 1 and 2 (the app runs on both)."""

from __future__ import annotations

import numpy as np

trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # (its name before numpy 2)
