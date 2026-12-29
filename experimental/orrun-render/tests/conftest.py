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
    """The process's shared device, as the live view uses it: what one test compiled, the next one has."""
    from orrunrender.slang import shared_device

    return shared_device("vulkan")[1]


# The live view's tests, a CI part of their own (.github/workflows/renderer-tests.yml). pytest-xdist (--dist loadgroup)
# keeps each of these modules, and those whose module-wide fixture is slow to make, on one worker: what one test compiled,
# the next one has. All of them on one worker took 40 to 50 minutes in a row
_VIEW = {"test_night_live", "test_ntc", "test_retile", "test_slang_ground", "test_slang_realtime", "test_slang_rt_lights"}
_ONE_WORKER = {"test_ntc", "test_field_shell", "test_moving_wrinkles"}


@pytest.fixture(scope="module", autouse=True)
def _view_programs_of_the_scene(request):
    """The live view's tests draw with the path tracer that has only what their scene uses, plus the view's own part. The
    app's view compiles all of it, since its scene changes: over five minutes and 6 GB on lavapipe, against one minute and
    2 GB. test_full_program.py checks that both draw the same bits."""
    if request.module.__name__ not in _VIEW:
        yield
        return
    pytest.importorskip("slangpy")
    from orrunrender.slang import SlangRenderer

    with pytest.MonkeyPatch.context() as mp:
        trim_view(mp, SlangRenderer)
        yield


def trim_view(mp, cls) -> None:
    switches, init = cls.still_switches, cls.__init__

    def __init__(self, *a, **k):
        init(self, *a, **{**k, "still": True})

    mp.setattr(cls, "still_switches", lambda self: {**switches(self), "PT_LIVE": True})
    mp.setattr(cls, "__init__", __init__)


def pytest_collection_modifyitems(config, items):
    if not config.pluginmanager.hasplugin("xdist"):
        return
    for it in items:
        name = it.module.__name__
        if name in _ONE_WORKER | _VIEW:
            it.add_marker(pytest.mark.xdist_group(name))
