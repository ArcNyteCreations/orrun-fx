"""TEMP diagnostic (S2 CUDA illegal access): each case in its own process so a crash doesn't poison CUDA."""
import os
import subprocess
import sys
import textwrap


CASES = {
"views_nested_big": """
import numpy as np, warp as wp
n=4000; lo=np.random.rand(n,3).astype(np.float32); hi=lo+0.01
L=wp.array(lo,dtype=wp.vec3,device='cuda:0'); H=wp.array(hi,dtype=wp.vec3,device='cuda:0')
bv=[wp.Bvh(L[a:a+1000],H[a:a+1000],leaf_size=LEAF) for a in range(0,n,1000)]
@wp.kernel
def k(ids: wp.array(dtype=wp.uint64), out: wp.array(dtype=int)):
    i=wp.tid(); o=wp.vec3(float(i%64)/64.0,float(i//64)/64.0,-1.0); d=wp.vec3(0.0,0.0,1.0); c=int(0)
    for j in range(ids.shape[0]):
        q=wp.bvh_query_ray(ids[j],o,d); li=int(0)
        while wp.bvh_query_next(q,li,1.0e30):
            c+=1
    out[i]=c
ids=wp.array(np.array([b.id for b in bv],dtype=np.uint64),dtype=wp.uint64,device='cuda:0')
out=wp.zeros(4096,dtype=int,device='cuda:0'); wp.launch(k,dim=4096,inputs=[ids,out]); wp.synchronize(); print('sum',out.numpy().sum())
""",
"tiny_chunks": """
import numpy as np, warp as wp
for n in (1,2,3,4,5,9):
    lo=np.random.rand(n,3).astype(np.float32); L=wp.array(lo,dtype=wp.vec3,device='cuda:0'); H=wp.array(lo+0.1,dtype=wp.vec3,device='cuda:0')
    b=wp.Bvh(L,H,leaf_size=LEAF)
    @wp.kernel
    def k(id: wp.uint64, out: wp.array(dtype=int)):
        i=wp.tid(); q=wp.bvh_query_ray(id,wp.vec3(0.5,0.5,-1.0),wp.vec3(0.0,0.0,1.0)); li=int(0); c=int(0)
        while wp.bvh_query_next(q,li,1.0e30):
            c+=1
        out[i]=c
    out=wp.zeros(32,dtype=int,device='cuda:0'); wp.launch(k,dim=32,inputs=[b.id,out]); wp.synchronize(); print(n,'ok',out.numpy()[0])
""",
"nested_minimal": """
import numpy as np, warp as wp
n=4000; lo=np.random.rand(n,3).astype(np.float32); hi=lo+0.01
L=wp.array(lo,dtype=wp.vec3,device='cuda:0'); H=wp.array(hi,dtype=wp.vec3,device='cuda:0')
bv=[wp.Bvh(L[a:a+1000],H[a:a+1000],leaf_size=LEAF) for a in range(0,n,1000)]
tl=np.array([lo[a:a+1000].min(0) for a in range(0,n,1000)],np.float32); th=np.array([hi[a:a+1000].max(0) for a in range(0,n,1000)],np.float32)
TL=wp.array(tl,dtype=wp.vec3,device='cuda:0'); TH=wp.array(th,dtype=wp.vec3,device='cuda:0'); T=wp.Bvh(TL,TH)
@wp.kernel
def k(t: wp.uint64, ids: wp.array(dtype=wp.uint64), out: wp.array(dtype=int)):
    i=wp.tid(); o=wp.vec3(float(i%64)/64.0,float(i//64)/64.0,-1.0); d=wp.vec3(0.0,0.0,1.0); n=int(0)
    cq=wp.bvh_query_ray(t,o,d); c=int(0)
    while wp.bvh_query_next(cq,c,1.0e30):
        q=wp.bvh_query_ray(ids[c],o,d); li=int(0)
        while wp.bvh_query_next(q,li,1.0e30):
            n+=1
    out[i]=n
ids=wp.array(np.array([b.id for b in bv],dtype=np.uint64),dtype=wp.uint64,device='cuda:0')
out=wp.zeros(4096,dtype=int,device='cuda:0'); wp.launch(k,dim=4096,inputs=[T.id,ids,out]); wp.synchronize(); print('sum',out.numpy().sum())
""",
"renderer_chunks": """
import copy, numpy as np, warp as wp
from orrunrender import Renderer
from orrunrender import render as R
from orrunrender.bench import scenes
R.CHUNK_LEAF=LEAF
s=scenes.hybrid(48,48); n=len(s.gaussians)
for k in (2,13,40):
    s2=copy.deepcopy(s); s2.gaussians.chunks=np.diff(np.linspace(0,n,k+1).astype(np.int64))
    im=Renderer(s2,device='cuda:0').render(4,seed=3); print(k,'ok',float(im.mean()))
""",
}



if __name__ == "__main__":
    for case in sorted(CASES):
        for leaf in (1, 4):
            code = textwrap.dedent(CASES[case]).replace("LEAF", str(leaf))
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
            print(f"DIAG {case} leaf={leaf} rc={p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}", flush=True)
