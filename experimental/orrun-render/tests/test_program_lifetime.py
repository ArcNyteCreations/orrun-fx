"""Compiled programs stay for as long as their device (renderer.device_kernels). SlangPy 0.43.1 crashes in a later
create_shader_object once a program was freed on a device that lives on: film mode made and freed one a renderer, so
its preview helper and CI could crash at the second renderer (issue 607)."""
from __future__ import annotations

import gc
import weakref

import pytest

spy = pytest.importorskip("slangpy")


@pytest.fixture
def dev():
    from orrunrender.slang.renderer import make_device

    try:
        d = make_device("vulkan")
    except Exception as e:  # noqa: BLE001  (no Vulkan driver at all, not even lavapipe)
        pytest.skip(f"no Vulkan device: {e}")
    yield d
    d.close()


def test_film_renderers_on_one_device_share_a_kept_program(dev):
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer

    r = FilmRenderer(S.cornell(8, 8, 4), "vulkan", device=dev)
    prog, pipe = r.prog, r.kernel or r._rg
    r.close()
    del r
    gc.collect()
    r = FilmRenderer(S.cornell(16, 8, 4), "vulkan", device=dev)  # the same features: nothing to compile again
    assert r.prog is prog and (r.kernel or r._rg) is pipe
    r.close()


def test_pipelines_go_and_programs_stay(dev, monkeypatch):
    from orrunrender.slang import renderer as R

    monkeypatch.setattr(R, "KEPT_PIPELINES", 2)

    class Pipe:
        pass

    progs, pipes = [], []
    for i in range(4):
        m = dev.load_module_from_source(f"life_{i}", "RWStructuredBuffer<uint> o;\n"
                                        f"[shader(\"compute\")][numthreads(1,1,1)] void main() {{ o[0] = {i}; }}\n")
        progs.append(R.kept_program(dev, [m], ["main"]))
        assert R.kept_program(dev, [m], ["main"]) is progs[-1]
        pipes.append(weakref.ref(R.kept_pipeline(dev, progs[-1], "k", Pipe)))
    gc.collect()
    assert [p() is not None for p in pipes] == [False, False, True, True]
    kept = R.device_kernels(dev)
    assert all(any(v is p for v in kept.values()) for p in progs)
