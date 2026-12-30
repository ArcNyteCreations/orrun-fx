"""The words of flat.py worked out in numpy, the plain way (no cells): what the card's answers are held against."""
import numpy as np; from flat import *
def uni(a,b,bl,r):
    lo=np.minimum(a,b)
    if bl==0: return lo
    if bl==1: return np.minimum(lo,(a+b-r)*np.sqrt(.5))
    if bl==2: return np.maximum(r,lo)-np.hypot(np.maximum(r-a,0),np.maximum(r-b,0))
    if bl==3: h=np.maximum(r-abs(a-b),0)/r; return lo-h*h*r*.25
    return np.maximum(lo,0)-np.hypot(np.maximum(-a,0),np.maximum(-b,0))
def ev(F,w,p,trace=None):
    P=np.asarray(F.par,np.uint32); f=P.view(np.float32).astype(float); E=np.asarray(F.edge); S=np.asarray(F.seg); st=[]; i=0; fl=lambda a:np.asarray(a,np.uint32).view(np.float32).astype(float)
    while i<len(w):
        t=w[i]>>28; d=w[i]&0xFFFFFFF; ax=lambda k:p@f[d+4*k:d+4*k+3]+f[d+4*k+3]
        if t==PSET: q=fl(w[i+1:i+1+4*(w[i]&255)]).reshape(-1,4); st.append((p@q[:,:3].T+q[:,3]).max(1))
        elif t==POLY:
            e=E[P[d+8]+np.asarray(w[i+2:i+2+w[i+1]])]; x=np.stack([ax(0),ax(1)],1)[:,None]; D=e[:,2:]-e[:,:2]; W=x-e[:,:2]; L=(D*D).sum(1); u=np.clip((W*D).sum(2)/L,0,1)[...,None]; dd=np.linalg.norm(W-u*D,axis=2); cr=(W[...,0]*D[:,1]-W[...,1]*D[:,0])/np.sqrt(L); m=dd.min(1); s=np.where(dd<m[:,None]+1e-9,abs(cr),-1).argmax(1); st.append(m*np.where(cr[np.arange(len(p)),s]<0,-1,1))
        elif t in(BOX,CYL):
            l=np.stack([ax(0),ax(1),ax(2)],1); g=f[d+12:d+16]
            if t==BOX: q=abs(l)-(g[:3]-g[3]); st.append(np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-g[3])
            else:
                A=np.hypot(l[:,0],l[:,1])-g[0]; B=abs(l[:,2])-g[1]; r=g[2]
                st.append(np.maximum(np.maximum(A,B),(A+B+r)*np.sqrt(.5)) if g[3]>0 else -uni(-A-r,-B-r,4,0)-r)
        elif t==SEGS:
            q=S[P[d]+np.asarray(w[i+2:i+2+w[i+1]])]; a,b=q[:,:3],q[:,4:7]; D=b-a; W=p[:,None]-a; u=np.clip((W*D).sum(2)/(D*D).sum(1),0,1); st.append((np.linalg.norm(W-u[...,None]*D,axis=2)-(q[:,3]+(q[:,7]-q[:,3])*u)).min(1)/f[d+2])
        elif t==7: st.append(-st.pop())
        else:
            b=st.pop(); a=st.pop(); r=fl([w[i+1]])[0]; b=-b if w[i]&16 else b; st.append(-uni(-a,-b,w[i]&7,r) if w[i]&8 else uni(a,b,w[i]&7,r))
        if trace is not None and t!=OP: trace.append((t,st[-1].copy()))
        i+=step(w,i)
    return st[0]
