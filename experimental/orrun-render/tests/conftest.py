"""Shared fixtures for the renderer tests."""

import pytest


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
