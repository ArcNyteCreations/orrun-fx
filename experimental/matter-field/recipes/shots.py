"""Gray pictures of either side with one soft lamp and a sky that corners shut out: every ray goes through the side's own hits."""
import numpy as np; from png import save
def shade(trace,o,d,rg,ao=6,lamp=(5.5,-1.5,8.5),size=.5):
    h=trace(o,d); hit=(h[:,3]>=0)&(h[:,3]<1e29); out=np.full(len(o),.035); 
    if not hit.any(): return out
    n=h[hit,:3].astype(float); n*=-np.sign((n*d[hit]).sum(1))[:,None]; p=o[hit]+d[hit]*h[hit,3:]+n*.002; u=rg.normal(size=(len(p),3)); u/=np.linalg.norm(u,axis=1)[:,None]; L=np.asarray(lamp)+size*u-p; r=np.linalg.norm(L,axis=1); L/=r[:,None]; c=np.maximum((n*L).sum(1),0)
    s=trace(p,L)[:,3]; lit=~((s>=0)&(s<r)); sky=np.zeros(len(p))
    for _ in range(ao): u=rg.normal(size=p.shape); u/=np.linalg.norm(u,axis=1)[:,None]; q=n+.999*u; q/=np.linalg.norm(q,axis=1)[:,None]; s=trace(p,q)[:,3]; sky+=np.where((s>=0)&(s<1e29),np.minimum(s/1.5,1)*.45,.6+.4*q[:,2])/ao
    hv=L-d[hit]; hv/=np.linalg.norm(hv,axis=1)[:,None]; out[hit]=.55*(c*lit*np.minimum(38/r**2,3)*.9+sky*.5)+.12*lit*np.maximum((n*hv).sum(1),0)**60*np.minimum(38/r**2,3); return out
def shot(trace,e,look,fov,W,H,path,passes=4,seed=0,ao=6):
    rg=np.random.default_rng(seed); e=np.asarray(e,float); f=np.asarray(look,float)-e; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); im=np.zeros(W*H); y,x=np.meshgrid(np.arange(H),np.arange(W),indexing='ij')
    for k in range(passes):
        X=(x+(k%2)*.5+rg.random((H,W))*.5)/W*2-1; Y=(y+(k//2%2)*.5+rg.random((H,W))*.5)/H*2-1; d=f+a*(X[...,None]*r-Y[...,None]*u*H/W); d/=np.linalg.norm(d,axis=2)[...,None]; im+=shade(trace,np.tile(e,(W*H,1)),d.reshape(-1,3),rg,ao)
    v=im.reshape(H,W)/passes; v=v*(1+v/2.2)/(1+v); save(path,np.repeat((np.clip(v,0,1)**(1/2.2)*255+.5).astype(np.uint8)[...,None],3,2))
