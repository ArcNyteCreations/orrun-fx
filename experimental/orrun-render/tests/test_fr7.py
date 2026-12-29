# SPDX-License-Identifier: GPL-3.0-or-later
"""FR7 gate harness (orrunrender.bench.fr7) and the blind A/B page (fr7_ab), without a GPU: the bars and
the page. The renders themselves run on the 4090 (slang-render only=fr7, by hand)."""

import json
import time
import re

import numpy as np
import pytest

from orrunrender.bench import fr7
from orrunrender.bench import fr7_ab


def _good() -> dict:
    view = {"flip_mean": 0.05, "noise_flip_mean": 0.04, "flip_edges": 0.07, "noise_flip_edges": 0.06,
            "specks_pass": True}
    return {
        "hero": {"props": {"SciFiHelmet": {"views": {"wide": dict(view)}}}, "scene": {"vram_gb": 3.2}},
    }


def test_gate_passes_a_good_report():
    assert fr7.gate(_good()) == []


@pytest.mark.parametrize("break_it, says", [
    (lambda r: r["hero"]["props"]["SciFiHelmet"]["views"]["wide"].update(flip_edges=0.2), "FLIP edges"),
    (lambda r: r["hero"]["props"]["SciFiHelmet"]["views"]["wide"].update(specks_pass=False), "edge specks"),
    (lambda r: r["hero"]["scene"].update(vram_gb=17.5), "GPU memory"),
    (lambda r: r["hero"]["scene"].update(vram_gb=None), "GPU memory"),  # no measurement is no pass
    (lambda r: r.pop("hero"), "hero: no result"),
    (lambda r: r["hero"]["props"].update(Corset={"error": "boom"}), "hero Corset: boom"),
])
def test_gate_names_what_broke(break_it, says):
    r = _good()
    break_it(r)
    bad = fr7.gate(r)
    assert bad and any(says in b for b in bad), bad


def _fake_run(tmp_path, shots=3):
    Image = pytest.importorskip("PIL.Image")  # pillow: the bench extra (the 4090 job and the slang part have it)

    for i in range(shots):
        d = tmp_path / "ab" / f"shot{i}"
        d.mkdir(parents=True)
        Image.new("RGB", (8, 6), (200, 10 * i, 0)).save(d / "orrun.png")
        Image.new("RGB", (8, 6), (0, 10 * i, 200)).save(d / "reference.png")
    (tmp_path / "ab" / "half").mkdir()  # a pair missing its reference is left out
    Image.new("RGB", (8, 6)).save(tmp_path / "ab" / "half" / "orrun.png")
    return tmp_path


def test_ab_page_is_blind_and_complete(tmp_path):
    run = _fake_run(tmp_path)
    assert [s for s, _, _ in fr7_ab.pairs(run)] == ["shot0", "shot1", "shot2"]
    page = fr7_ab.build(run, seed=3)
    assert page.count('<section class="shot"') == 3
    assert "orrun.png" not in page and "reference.png" not in page and "shot0" in page  # names only in the reveal
    blob = re.search(r'atob\("([^"]+)"\)', page).group(1)
    import base64

    key = json.loads(base64.b64decode(blob)[::-1])
    order = fr7_ab.order(["shot0", "shot1", "shot2"], 3)
    assert key == [1 if order[s] else 2 for s in ("shot0", "shot1", "shot2")]
    assert fr7_ab.build(run, seed=3) == page  # the seed fixes the order


def test_ab_page_shuffles_sides():
    sides = fr7_ab.order([f"s{i}" for i in range(40)], 7)
    assert 8 < sum(sides.values()) < 32  # ours is not always on one side


def test_ab_needs_pairs(tmp_path):
    with pytest.raises(ValueError):
        fr7_ab.build(tmp_path)


def test_vram_without_a_reading_is_none():
    vp = fr7.VramPeak()
    vp.base, vp.peak = 1000.0, 1000.0  # nothing seen above the baseline
    assert vp.gb is None
    vp.peak = 3048.0
    assert vp.gb == 2.0


def test_import_step_caps_the_longest_axis(monkeypatch):
    from types import SimpleNamespace

    from orrunfx.unified import bricks as B
    from orrunfx.unified import materials as UM

    part = SimpleNamespace(points=np.array([[0, 0, 0], [2.0, 0, 0], [0, 1.0, 0]], np.float32))
    monkeypatch.setattr(UM.C, "texel_size", lambda parts: 1e-3)  # 1 mm texels
    step = fr7.import_step([part], cells=500)
    assert step * 1e-3 * 8 / B.BRICK * 500 == pytest.approx(2.0)  # 500 cells span the 2 m axis
    assert fr7.import_step([part], cells=10**6) == 0.75  # never finer than the importer's own default


def test_child_part_failure_is_a_row(tmp_path):
    row = fr7.run_child(tmp_path, "no_such_part", quick=True, budget=120, log=lambda s: None)
    assert "error" in row and any("no_such_part" in line for line in row["tail"])


def test_child_over_budget_is_killed(tmp_path):
    t0 = time.perf_counter()
    row = fr7.run_child(tmp_path, "hero", quick=True, budget=0.05, log=lambda s: None)
    assert row["error"].startswith("timeout") and time.perf_counter() - t0 < 30
