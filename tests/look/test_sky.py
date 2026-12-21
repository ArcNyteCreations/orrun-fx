# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx.look.sky: Blender 5's multiple-scattering Sky Texture, ported (docs/plans/lighting.md Acceptance 1)."""

import numpy as np
import pytest

from orrunfx.look import sky as S

DIRS = np.array([[0, 0, 1], [1, 0, 0.1], [-1, 0, 0.1], [0, 1, 0.3], [0.6, -0.6, 0.5]], float)
# Blender 5.0.1 Cycles (bpy, CPU), Sky Texture MULTIPLE_SCATTERING without the sun disc, a 0.5 degree camera looking
# along each direction (2026-12-21)
CYCLES = {
    (15.0, 0.0): [[0.6205, 1.2667, 2.6555], [4.5869, 6.7596, 8.5128], [4.5868, 6.7596, 8.5127],
                  [25.141, 25.741, 24.571], [1.2722, 2.5314, 4.8762]],
    (40.0, 60.0): [[1.1375, 2.2624, 4.5994], [10.236, 14.636, 18.108], [7.8410, 11.959, 15.500],
                   [3.4850, 6.3526, 10.931], [1.9488, 3.7951, 7.2813]],
}


@pytest.mark.parametrize("sun", list(CYCLES))
def test_sky_matches_cycles(sun):
    d = DIRS / np.linalg.norm(DIRS, axis=1, keepdims=True)
    ours = S.radiance(S.SkySettings(sun_elevation=sun[0], sun_rotation=sun[1], sun_disc=False), d)
    assert ours == pytest.approx(np.array(CYCLES[sun]), rel=0.015)


def test_sky_map_is_the_same_sky_as_an_equirect():
    """The baked map follows Blender's equirect (+X at the centre, +Y a quarter to the left) as the HDRI path does."""
    s = S.SkySettings(sun_elevation=30.0, sun_rotation=40.0, sun_disc=False)
    m = S.sky_map(s, 256)
    h, w = m.shape[:2]
    for d, (u, v) in (((1.0, 0.0, 0.0), (0.5, 0.5)), ((0.0, 1.0, 0.0), (0.25, 0.5)), ((0.0, -1.0, 0.0), (0.75, 0.5))):
        x, y = int(u * w), min(int(v * h), h - 1)
        e = np.array(d) + np.array([0.0, 0.0, 0.02])  # just above the horizon row
        ref = S.radiance(s, (e / np.linalg.norm(e))[None])[0]
        assert m[y - 1, x] == pytest.approx(ref, rel=0.08)
