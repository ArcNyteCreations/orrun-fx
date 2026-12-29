# SPDX-License-Identifier: GPL-3.0-or-later
"""How long numpy takes for a matrix as large as the cloth solver's coarse one, by the number of threads."""

import os
import subprocess
import sys

ONE = """
import time, sys, os, numpy as np
r = np.random.default_rng(1).random((432, 432)); a = r @ r.T + np.eye(432)
def t(f):
    got = []
    for _ in range(12):
        s = time.perf_counter(); f(); got.append(1e3 * (time.perf_counter() - s))
    return f"{sorted(got)[6]:.1f} (worst {max(got):.1f})"
print("LINALG threads", os.environ.get("OPENBLAS_NUM_THREADS", "as it is"), "| inv", t(lambda: np.linalg.inv(a)), "| cholesky", t(lambda: np.linalg.cholesky(a)),
      "| eigh", t(lambda: np.linalg.eigh(a)), "| product", t(lambda: a @ a), "ms", flush=True)
"""
print("LINALG processors", os.cpu_count(), flush=True)
for n in (None, 1, 2, 4, 8, None):
    env = {k: v for k, v in os.environ.items() if "NUM_THREADS" not in k}
    subprocess.run([sys.executable, "-c", ONE], env=env if n is None else env | {"OPENBLAS_NUM_THREADS": str(n)}, check=False)
subprocess.run([sys.executable, "-c", "import numpy, sys; numpy.show_config(); print('LINALG', sys.version, numpy.__version__)"], check=False)
