"""N0 real-time harness: runs end to end on a tiny image (timings on the CPU mean nothing)."""

import numpy as np

from orrunrender import realtime as RT
from orrunrender.bench import scenes as S


def test_orbit_keeps_distance_and_target():
    cam = S.skin().camera
    cams = RT.orbit(cam, 5, 30.0)
    d0 = np.linalg.norm(np.subtract(cam.position, cam.target))
    for c in cams:
        assert np.isclose(np.linalg.norm(np.subtract(c.position, c.target)), d0)
        assert c.target == cam.target
    assert np.allclose(cams[2].position, cam.position)  # the middle frame is the original view


def test_measure_runs_and_still_frames_converge(device):
    rep = RT.measure(S.cornell(), "cornell", 24, 16, frames=3, scored_frames=2, converged_spp=256,
                     still_frames=64, device=device)
    d = rep.as_dict()
    assert len(d["frame_ms"]) == 3 and d["fps"] > 0
    assert d["still_frames"][0] == 1 and d["still_frames"][-1] == 64
    flips = [f for f in d["still_flip"] if f is not None]
    if flips:  # flip-evaluator installed: accumulating must get closer to the converged image
        assert flips[-1] < flips[0]
    assert "cornell" in RT.report_md([rep])
