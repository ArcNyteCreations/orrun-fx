# SPDX-License-Identifier: GPL-3.0-or-later
"""A pointer moved back by a constant (``p + b - 1u``) resets the driver of NVIDIA cards (617) and does nothing wrong in Mesa, so
no test without a card sees it: fm_claim in 2026-12, and an inflow kept full, found in the 4090's full run of 2026-12-30."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
BACK = re.compile(r"\*\)\s*\((?:[^()]|\([^()]*\))*[\w)\]]\s-\s*\d+u?\s*\)"  # (T*)(p + i - 1u)
                  r"|\w\*\s+\w+\s*=\s*[\w.>-]+(?:\s*\+[^;()]*)?\s-\s*\d+u?\s*;")  # T* q = p + i - 1u;


def test_no_shader_moves_a_pointer_back_by_a_constant():
    assert BACK.search("((Atomic<uint>*)(o.held + b - 1u)).add(1u);") and BACK.search("float* v = s.x + i - 1;")
    assert not BACK.search("((Atomic<uint>*)(o.held + bucket)).add(1u);") and not BACK.search("float* v = s.x + (i - 1);")
    files = [f for d in ("src", "experimental/orrun-render/src") for f in (ROOT / d).rglob("*.slang")]
    assert len(files) > 40
    found = [f"{f.relative_to(ROOT)}:{n}: {line.strip()}" for f in files
             for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if BACK.search(line)]
    assert not found, "work the number out first: " + "; ".join(found)
