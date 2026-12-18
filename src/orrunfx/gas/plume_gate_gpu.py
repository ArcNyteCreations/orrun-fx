# SPDX-License-Identifier: GPL-3.0-or-later
"""The 4090 plume gate as a plain script (slang-render's cmd input runs a file without arguments):
``python src/orrunfx/gas/plume_gate_gpu.py`` = ``python -m orrunfx.gas.plume_gate --full``."""

from orrunfx.gas.plume_gate import main

if __name__ == "__main__":
    raise SystemExit(main(["--full"]))
