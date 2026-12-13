"""TEMP diagnostic (S2 CUDA illegal access): each case in its own process so a crash doesn't poison CUDA."""
import os
import subprocess
import sys
import textwrap


CASES = {
"cached": """
import copy, time, numpy as np, warp as wp
from orrunrender import Renderer
from orrunrender.bench import scenes
def split(sc,k):
    s=copy.deepcopy(sc); n=len(s.gaussians)
    cuts=np.sort(np.random.default_rng(0).choice(np.arange(1,n),k-1,replace=False)); s.gaussians.chunks=np.diff(np.concatenate([[0],cuts,[n]])); return s
for name,sc in (("hybrid",scenes.hybrid(48,48)),("groom",scenes.groom(40,40,strands=200))):
    for k in (1,1,9):
        s=sc if k==1 else split(sc,k)
        t=time.perf_counter(); r=Renderer(s,device='cuda:0',cache=True)
        for f in range(3): r.update_cache(seed=f)
        wp.synchronize(); tu=time.perf_counter()-t
        im=r.render(2,seed=5); wp.synchronize()
        print(name,k,'update+build s',round(tu,2),'total s',round(time.perf_counter()-t,2),'mean',float(im.mean()),'sum',float(im.sum()),flush=True)
""",
}



if __name__ == "__main__":
    for case in sorted(CASES):
        for leaf in (4,):
            code = textwrap.dedent(CASES[case]).replace("LEAF", str(leaf))
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
            print(f"DIAG {case} leaf={leaf} rc={p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}", flush=True)
