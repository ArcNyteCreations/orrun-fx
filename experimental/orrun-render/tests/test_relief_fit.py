"""D1 relief gate (docs/plans/data-fitted-hand-d1.md): the shipped skin relief, made on a flat patch on the CPU and
shaded, against the texture statistics of the three Commons reference photos. No render, no GPU."""

import numpy as np
import pytest

pytest.importorskip("PIL.Image")
pytest.importorskip("scipy")

from orrunrender.bench import relief_fit as F  # noqa: E402


def test_patch_is_the_recipes_relief():
    """The patch's height is the renderer reference's: ridges only on friction skin, furrows a few hundredths of a
    millimetre deep, pores pitted into the crests."""
    tip = F.height(F.KINDS["fingertip"], 3.0, px=96)
    back = F.height(F.KINDS["back_of_hand"], 3.0, px=96)
    assert tip.max() <= 0 and back.max() <= 0
    assert 0.05 < -tip.min() < 0.3  # ridge (0.07 mm) + pore pits
    assert 0.01 < -back.min() < 0.12  # microrelief furrows (0.034 mm on the hand, x unevenness)
    flat = F.height(F.KINDS["back_of_hand"], 3.0, px=96, look={"depth": 0.0, "depth.hand": 0.0})
    assert np.abs(flat).max() < np.abs(back).max() * 0.6  # what is left is follicle pores


def test_envelope_takes_its_own_relief_and_refuses_flat_skin():
    """A synthetic 'photo' of the shipped back-of-hand relief: the shipped patch lands inside its crop
    envelope at the right scale; a patch with no furrows (pores only) does not."""
    kind = F.KINDS["back_of_hand"]
    big = F.height(kind, 30.0, px=1024, seed=99)  # the nominal frame (6 mm) is a fifth of it
    photo = (F.shade(big, 30.0, 60.0) * 255 + 0.5).astype(np.uint8)
    tg = F.photo_targets(photo, kind)
    lo, key, z = F.loss(kind, tg)
    assert lo <= F.Z_MAX, (key, z)
    lo_flat, _key, _z = F.loss(kind, tg, look={"depth": 0.0, "depth.hand": 0.0})
    assert lo_flat > 2 * F.Z_MAX


@pytest.fixture(scope="module")
def photos():
    from orrunrender.bench import fr7, fr7_grown

    got = fr7_grown.load_photos(fr7._fetch, fr7.cache_dir() / "photos", log=print)
    missing = set(fr7_grown.PHOTOS) - set(got)
    assert not missing, f"Commons photos did not download: {sorted(missing)} (network; the CI doctor re-runs it)"
    return got


def test_shipped_relief_against_the_commons_photo_envelopes(photos):
    """The target is every photo inside Z_MAX; D1 reached it on the back of the hand only (relief_fit.D1_MEASURED,
    the misses are on the fit board for D3). This holds the relief to no worse than that, and the back of the hand
    inside the target."""
    rows = F.gate(photos)
    print({k: (v["scale"], v["max_z"], v["pass"], v["z"]) for k, v in rows.items()})
    worse = {k: v for k, v in rows.items() if not v["no_worse"]}
    assert not worse, worse
    assert rows["back_of_hand"]["pass"], rows["back_of_hand"]
