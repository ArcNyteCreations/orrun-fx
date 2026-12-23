"""Shared fixtures for the renderer tests."""

import ctypes
import gc
import sys

import pytest


@pytest.fixture(autouse=True)
def _give_memory_back():
    """Close the renderers a test dropped, and hand their memory back. glibc keeps what a closed device freed (about
    0.3 GB a renderer on lavapipe), so a long run grew to 6 GB a process and CI's machine ran out."""
    yield
    if "slangpy" in sys.modules:
        gc.collect()
        if sys.platform == "linux":
            ctypes.CDLL(None).malloc_trim(0)


@pytest.fixture(autouse=True)
def _warp_oracle_sampling(monkeypatch):
    """Film tests render with the Warp-era sampling. The frozen Warp pictures are same-seed, same-stream oracles, and
    film v2's sampling (two light samples at diffuse vertices, throughput roulette in skin walks, lamps sampled by solid
    angle) draws other random numbers. test_film_v2_sampling_is_unbiased checks the v2 defaults against it."""
    try:
        from orrunrender.slang import FilmRenderer
    except ImportError:  # no slangpy: nothing to set
        return
    monkeypatch.setattr(FilmRenderer, "lamb_nee", 1)
    monkeypatch.setattr(FilmRenderer, "walk_thr_rr", 0)
    monkeypatch.setattr(FilmRenderer, "light_spherical", False)


@pytest.fixture(scope="session")
def view_dev():
    """The process's shared device, as the live view uses it. Its full path tracer (pt.slang with every feature) takes
    lavapipe about six minutes and 6 GB to compile, so the view's tests compile it once, here. A test that only wants a
    picture passes still=True: the same bits from a program that leaves out what the scene has none of."""
    from orrunrender.slang import shared_device

    return shared_device("vulkan")[1]


def _views(item) -> bool:
    return item is not None and (item.module.__name__ in _VIEW or "view_dev" in item.fixturenames)


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    """After the last of the view's tests, free their device: it holds about 4 GB. (On a pytest-xdist worker, which gets
    them all in a row.)"""
    if hasattr(item.config, "workerinput") and _views(item) and not _views(nextitem) and "orrunrender.slang.renderer" in sys.modules:
        sys.modules["orrunrender.slang.renderer"].drop_device("vulkan")


# With pytest-xdist (--dist loadgroup), what stays on one worker: the live view's tests (view_dev; test_ntc compiles
# its neural twin, and two such compiles at once run a 16 GB machine out of memory), and modules whose module-wide
# fixture is slow to make
_VIEW = {"test_ntc", "test_retile", "test_slang_realtime", "test_slang_rt_lights"}
_ONE_WORKER = {"test_relief_fit", "test_field_shell"}


def pytest_collection_modifyitems(config, items):
    if not config.pluginmanager.hasplugin("xdist"):
        return
    for it in items:
        if _views(it):
            it.add_marker(pytest.mark.xdist_group("view"))
        elif it.module.__name__ in _ONE_WORKER:
            it.add_marker(pytest.mark.xdist_group(it.module.__name__))
