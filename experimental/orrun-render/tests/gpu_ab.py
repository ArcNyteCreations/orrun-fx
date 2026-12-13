"""TEMP: same-machine frame time, pre-S2 renderer vs this branch (S2 chunk walk)."""
import subprocess, sys, os
CODE = '''
import sys, warp as wp
wp.config.quiet = True
import orrunrender, orrunrender.realtime as RT
from orrunrender.bench import scenes as S
print("using", orrunrender.__file__, flush=True)
for name in ("cornell", "hybrid", "skin"):
    for cache in (False, True):
        r = RT.measure(S.SCENES[name](), name, 1920, 1080, frames=30, converged_spp=16, still_frames=0, scored_frames=1,
                       device="cuda:0", cache=cache)
        print("AB", sys.argv[1], name, "+cache" if cache else "", round(r.as_dict()["median_frame_ms"], 2), flush=True)
'''
for label, src in (("pre-S2", os.path.join(os.environ.get("GITHUB_WORKSPACE", "/tmp"), ".pre", "experimental", "orrun-render", "src")), ("now", os.path.abspath("src")),
                   ("pre-S2", os.path.join(os.environ.get("GITHUB_WORKSPACE", "/tmp"), ".pre", "experimental", "orrun-render", "src")), ("now", os.path.abspath("src"))):
    env = dict(os.environ, PYTHONPATH=src)
    subprocess.run([sys.executable, "-c", CODE, label], env=env, timeout=1800)
