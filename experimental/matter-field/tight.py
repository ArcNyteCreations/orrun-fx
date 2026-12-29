# Tight boxes for pieces, from the pieces themselves: every spot of a patch that is on the joined surface inside the padded cell.
import numpy as np
def tight(z,G=40,R=.92):
    L=z['leaf']; first=z['first'].astype(int); cnt=z['count'].astype(int); tab=z['table'].astype(int); q=z['oct']/32767.; c=z['coef']/16383.
    n=np.stack([q[:,0],q[:,1],1-np.abs(q).sum(1)],1); neg=n[:,2]<0; xy=(1-np.abs(n[:,1::-1]))*np.where(n[:,:2]>=0,1,-1); n[neg,:2]=xy[neg]; n/=np.linalg.norm(n,axis=1)[:,None]
    u=np.cross(n,np.eye(3)[np.argmin(np.abs(n),1)]); u/=np.linalg.norm(u,axis=1)[:,None]; v=np.cross(n,u)
    g=np.linspace(-R,R,G); a,b=[m.ravel() for m in np.meshgrid(g,g)]; bs=lambda a,b:np.stack([np.ones_like(a),a,b,a*a,a*b,b*b,a**3,a*a*b,a*b*b,b**3],-1); H=c@bs(a,b).T; st=g[1]-g[0]; own=np.repeat(np.arange(len(L)),cnt)
    lo=np.full((len(L),3),9.); hi=-lo
    for i in range(len(n)):
        x=a[:,None]*u[i]+b[:,None]*v[i]+H[i][:,None]*n[i]; x=x[(np.abs(x)<.52+st).all(1)]; l=own[i]
        if cnt[l]>1 and len(x):
            on=np.zeros(len(x),bool); js=[j for j in range(first[l],first[l]+cnt[l])]; slack=st*1.5; F={j:x@n[j]-(bs(x@u[j],x@v[j])*c[j]).sum(1) for j in js if j!=i}; me=i-first[l]
            others=[j for j in js if j!=i]
            for m in range(1<<len(others)):   # every state the others could have within one grid step
                w=0; ok=np.ones(len(x),bool)
                for k,j in enumerate(others):
                    if (m>>k)&1: w|=1<<(j-first[l]); ok&=F[j]<slack
                    else: ok&=F[j]>-slack
                if ((tab[l]>>w)&1)!=((tab[l]>>(w|1<<me))&1): on|=ok
            x=x[on]
        if len(x): lo[l]=np.minimum(lo[l],x.min(0)); hi[l]=np.maximum(hi[l],x.max(0))
    bad=lo[:,0]>8; lo[bad]=-.52; hi[bad]=.52; m=.006
    lo=np.maximum(lo-m,-.52); hi=np.minimum(hi+m,.52); return (L[:,:3]+lo*L[:,3:]).astype(np.float32),(L[:,:3]+hi*L[:,3:]).astype(np.float32)
if __name__=='__main__':
    import sys
    for f in sys.argv[1:]:
        z=dict(np.load(f)); lo,hi=tight(z); z['lohi']=np.concatenate([lo,hi],1); np.savez_compressed(f,**z); print(f,'box volume of cell',(np.prod(hi-lo,1)/z['leaf'][:,3]**3).mean())
