import sys,time,numpy as np; from orrunrender.slang import renderer as RR; from corner import Corner; from recipes import Recipes
OUT=sys.argv[2]; C=Corner(sys.argv[1]); dev=RR.make_device('vulkan'); print(dev.info.adapter_name,len(C.names),'shapes',len(C.which),'placed',flush=True)
t=time.time(); R=Recipes(dev,C.progs); print('compiled',round(time.time()-t,1),flush=True); t=time.time(); R.all(); print('built',round(time.time()-t,1),'cells',len(R.np['head']),{k:round(v/1e6,2) for k,v in R.bytes.items()},flush=True)
cls=R.np['head'][:,1]>>28; w=R.np['head'][:,1]&0xFFFFFFF; print('cells flat/bulging/hollow/both',np.bincount(cls,minlength=4),'words mean',w.mean(),'p99',np.quantile(w,.99),'max',w.max()); R.place(C.which,C.mats)
def cam(e,look,W,H,fov):
    e=np.asarray(e,float); f=np.asarray(look,float)-e; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); y,x=np.meshgrid((np.arange(H)+.5)/H*2-1,(np.arange(W)+.5)/W*2-1,indexing='ij'); d=f+a*(x.reshape(-1,1)*r-y.reshape(-1,1)*u*H/W); return np.tile(e,(W*H,1)),d/np.linalg.norm(d,axis=1)[:,None]
if __name__=='__main__':
    W,H=640,480; o,d=cam((6.6,2.6,1.9),(.6,-.4,2.6),W,H,66); t=time.time(); h=R.trace(o,d); print('traced',time.time()-t); k=R.trace(o,d,count=True); np.savez(OUT+'/v1.npz',h=h,k=k,d=d,o=o)
    hit=h[:,3]>0; print('hit',hit.mean(),'boxes a ray',k[hit,0].mean(),'evals',k[hit,1].mean(),'max',k[:,1].max())
    from png import save; L=np.array([.45,.5,.74]); s=np.where(hit,.15+.75*np.clip(h[:,:3]@L,0,1)+.1*np.clip(-(h[:,:3]*d).sum(1),0,1),.05); save(OUT+'/v1.png',(np.clip(s,0,1)**(1/2.2)*255).astype(np.uint8).reshape(H,W))
    rng=np.random.default_rng(0); i=rng.choice(np.flatnonzero(hit),4000,replace=False); p=o[i]+d[i]*h[i,3:]; e=C.true(p); print('distance of hits from the true surface, um: median',np.median(np.abs(e))*1e6,'p99',np.quantile(np.abs(e),.99)*1e6,'max',np.abs(e).max()*1e6)
    i=rng.choice(W*H,6000,replace=False); t=np.zeros(len(i)); lim=np.where(h[i,3]>0,h[i,3],20.); real=h[i,3]>0; act=np.arange(len(i))   # nothing earlier on the way
    for _ in range(400):
        v=C.true(o[i[act]]+d[i[act]]*t[act,None]); t[act]+=np.maximum(v,2e-5); act=act[(v>2e-5)&(t[act]<lim[act]+.01)]
        if not len(act): break
    gap=lim-t; print('rays that should have stopped earlier (>0.2 mm):',(gap>2e-4).sum(),'of',len(i),'stopped with nothing there:',((gap<-2e-4)&real).sum(), 'worst',gap.max()); np.savez(OUT+'/bad.npz',i=i,gap=gap,t=t)
