"""Recipes on the card: ``Recipes`` cuts each shape's space into cells that keep only the parts near them (build.slang),
shrinks their boxes (tight.slang) and traces rays at them (trace.slang). Scratch test, not app code."""
import pathlib, time, numpy as np, slangpy as spy
from orrunrender.slang import renderer as RR
from flat import Flat, nodes, step
HERE=pathlib.Path(__file__).resolve().parent; B=spy.BufferUsage
BUF=B.shader_resource|B.unordered_access|B.copy_source|B.copy_destination|B.acceleration_structure_build_input
class Recipes:
    def __init__(s,dev,progs,smin=.0125,smax=.05,most=4,root=.4,caps=(1<<24,1<<20)):
        s.dev=dev; s.par=dict(smin=smin,smax=smax,most=most); s.root=root; s.levels=int(round(np.log2(root/smin))); s.caps=caps
        s.flat=Flat(); s.tapes=[s.flat.shape(p) for p,_ in progs]; s.bounds=[b for _,b in progs]; s.static()
        mx=max(nodes(t) for t in s.tapes); print('most parts and joins in one shape',mx,'words',max(map(len,s.tapes)),flush=True)
        o=spy.SlangCompilerOptions(); o.include_paths=[HERE]; s.K={}
        for n,f,d in(('big','build',{'MAXN':str(mx)}),('build','build',{'MAXN':'48'}),('mid','build',{'MAXN':'128'}),('tight','tight',{}),('trace','trace',{}),('count','trace',{'COUNT':'1'})):
            o.defines=d; ses=dev.create_slang_session(o); s.K[n]=dev.create_compute_kernel(ses.load_program(str(HERE/f'{f}.slang'),['main']))
        s.T=[s.buf(None,caps[0]*4) for _ in range(2)]; s.C=[s.buf(None,caps[1]*32) for _ in range(2)]; s.D=s.buf(None,caps[1]*32); s.DT=s.buf(None,caps[0]*4); s.cnt=s.buf(np.zeros(8,np.uint32)); s.zero=s.buf(np.zeros(8,np.uint32)); s.back=dev.create_buffer(size=32,usage=B.copy_destination,memory_type=spy.MemoryType.read_back)
    def buf(s,a,size=0): return s.dev.create_buffer(size=size,usage=BUF) if a is None else s.dev.create_buffer(usage=BUF,data=np.ascontiguousarray(a).reshape(-1).view(np.uint8))
    def static(s): s.st=dict(zip(('par_','edges','segs'),map(s.buf,s.flat.arrays())))
    def go(s,k,groups,arg=None,name='arg',**res):
        enc=s.dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur=spy.ShaderCursor(pe.bind_pipeline(s.K[k].pipeline)); cur[name]=arg
            for a,b in {**s.st,**res}.items():
                f=cur.find_field(a)
                if f.is_valid(): cur[a]=b
            pe.dispatch([65536,(groups+65535)//65536,1] if groups>65536 else [groups,1,1])
        return enc
    def build(s,ids):
        """Cells of the shapes ``ids``: (counts, cells, words) with the results left in s.D and s.DT."""
        dev=s.dev; roots=[]; words=[]; at=0
        for i in ids:
            lo,hi=s.bounds[i]; t=s.tapes[i]; n=np.maximum(np.ceil((hi-lo+2e-3)/s.root),1).astype(int); o=.5*(lo+hi)-.5*n*s.root+1.7e-4
            g=np.stack(np.meshgrid(*map(np.arange,n),indexing='ij'),-1).reshape(-1,3); r=np.zeros((len(g),8),np.uint32); r[:,:3]=(o+g*s.root).astype(np.float32).view(np.uint32); r[:,3]=np.float32(s.root).view(np.uint32); r[:,4]=at; r[:,5]=len(t); r[:,6]=i; roots.append(r); words.append(np.asarray(t,np.uint32)); at+=len(t)
        roots=np.concatenate(roots); w=np.concatenate(words); s.C[0].copy_from_numpy(roots); s.T[0].copy_from_numpy(w); s.cnt.copy_from_numpy(np.zeros(8,np.uint32)); n=len(roots); s.log=[n]
        for l in range(s.levels+1):
            a=dict(cells=n,roots=int(l==0),cap_tape=s.caps[0],cap_cell=s.caps[1],pad=0,**s.par); big=max(len(s.tapes[i]) for i in ids)>0 and l==0
            enc=s.go('big' if l<2 else 'mid' if l<3 else 'build',n if l==0 else 8*n,a,cells=s.C[l&1],tin=s.T[l&1],next=s.C[1-(l&1)],tout=s.T[1-(l&1)],done=s.D,tdone=s.DT,cnt=s.cnt)
            enc.copy_buffer(s.back,0,s.cnt,0,32); enc.copy_buffer(s.cnt,0,s.zero,0,8); dev.submit_command_buffer(enc.finish()); dev.wait()
            c=s.back.to_numpy().view(np.uint32).copy(); n=int(c[0]); s.log.append((n,int(c[2])))
            if c[4]: raise RuntimeError(f'ran out of room or lost a side: {c}')
            if n==0: break
        assert n==0,n; return int(c[2]),int(c[3])
    def finish(s,nc,tape0,boxes,head):
        enc=s.go('tight',nc,dict(cells=nc,tape0=tape0,pad0=0,pad1=0),done=s.D,tape=s.DT,boxes=boxes,head=head); s.dev.submit_command_buffer(enc.finish())
    def all(s):
        """Everything from nothing: one shape after another, each into its own stretch of the shared buffers."""
        cells=[];tapes=[];s.first=[];s.size=[];s.tape0=[]; f=t=0; bx=[];hd=[]
        for i in range(len(s.tapes)):
            nc,nw=s.build([i]); b,h=s.buf(None,nc*24),s.buf(None,nc*8); s.finish(nc,t,b,h); s.dev.wait(); bx.append(b.to_numpy()); hd.append(h.to_numpy()); tapes.append(s.DT.to_numpy()[:nw*4]); s.first.append(f); s.size.append((nc,nw)); s.tape0.append(t); f+=nc; t+=nw
        s.boxes,s.head,s.tape=[s.buf(np.concatenate(x)) for x in(bx,hd,tapes)]; s.blas=[]; s.keep=[]
        for i,b in enumerate(bx): b=b.view(np.float32).reshape(-1,6); a,k=RR._aabb_blas(s.dev,b[:,:3],b[:,3:]); s.blas.append(a); s.keep.append(k)
        s.np=dict(boxes=np.concatenate(bx).view(np.float32).reshape(-1,6),head=np.concatenate(hd).view(np.uint32).reshape(-1,2))
        s.bytes=dict(cells=f*32,tape=t*4,static=sum(x.size for x in s.st.values()),blas=sum(a.desc.size for a in s.blas) if hasattr(s.blas[0],'desc') else 0); return s
    def place(s,which,mats): s.which=which; s.mats=mats; s.tlas,s.k2=RR._tlas(s.dev,[s.blas[w] for w in which],mats); s.cell0=s.buf(np.asarray([s.first[w] for w in which],np.uint32))
    def res(s): return dict(cell0=s.cell0,boxes=s.boxes,head=s.head,tape=s.tape,tlas=s.tlas)
    def trace(s,o,d,shadow=0,count=False):
        f=lambda a:s.buf(np.concatenate([a,0*a[:,:1]],1).astype(np.float32)); n=len(o); hit=s.buf(np.zeros((n,4),np.float32)); enc=s.dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur=spy.ShaderCursor(pe.bind_pipeline(s.K['count' if count else 'trace'].pipeline)); cur['par']=dict(nrays=n,shadow=shadow,width=1024,pad=0)
            for a,b in {**s.st,**s.res(),'ro':f(o),'rd':f(d),'hit':hit}.items():
                if cur.find_field(a).is_valid(): cur[a]=b
            pe.dispatch([1024,(n+1023)//1024,1])
        s.dev.submit_command_buffer(enc.finish()); s.dev.wait(); return hit.to_numpy().view(np.float32).reshape(n,4).copy()
    # one contestant's side of the race
    wide=1024
    def bind(s,cur,o,d,hit,n,shadow):
        cur['par']=dict(nrays=n,shadow=shadow,width=1024,pad=0)
        for a,b in {**s.st,**s.res(),'ro':o,'rd':d,'hit':hit}.items():
            if cur.find_field(a).is_valid(): cur[a]=b
    @property
    def kernel(s): return s.K['trace']
    def room(s):
        """Spare room behind the shared buffers, so that a changed shape gets a new stretch and nothing else moves."""
        dev=s.dev; s.end=[sum(a for a,_ in s.size),sum(b for _,b in s.size)]; cap=[int(s.end[0]*1.5)+200000,int(s.end[1]*1.5)+2000000]; enc=dev.create_command_encoder()
        for k,w,c in(('boxes',24,cap[0]),('head',8,cap[0]),('tape',4,cap[1])): b=s.buf(None,w*c); enc.copy_buffer(b,0,getattr(s,k),0,w*(s.end[0] if k!='tape' else s.end[1])); setattr(s,k,b)
        dev.submit_command_buffer(enc.finish()); dev.wait(); s.tb,s.th=s.buf(None,24<<20),s.buf(None,8<<20)
    def edit(s,i,prog,bounds):
        """Shape ``i`` has a new recipe: only its cells are made again. Times in ms: recipe to words, cells, ray tracing tree."""
        dev=s.dev; t0=time.perf_counter(); s.tapes[i]=s.flat.shape(prog); s.bounds[i]=bounds; s.static(); t1=time.perf_counter(); nc,nw=s.build([i]); f,t=s.end; enc=s.go('tight',nc,dict(cells=nc,tape0=t,pad0=0,pad1=0),done=s.D,tape=s.DT,boxes=s.tb,head=s.th)
        enc.copy_buffer(s.boxes,24*f,s.tb,0,24*nc); enc.copy_buffer(s.head,8*f,s.th,0,8*nc); enc.copy_buffer(s.tape,4*t,s.DT,0,4*nw); dev.submit_command_buffer(enc.finish()); dev.wait(); t2=time.perf_counter()
        g=spy.AccelerationStructureBuildInputProceduralPrimitives(); g.aabb_buffers=[spy.BufferOffsetPair(s.tb)]; g.aabb_stride=24; g.primitive_count=nc; g.flags=spy.AccelerationStructureGeometryFlags.opaque; d=spy.AccelerationStructureBuildDesc(); d.inputs=[g]; d.flags=spy.AccelerationStructureBuildFlags.prefer_fast_trace
        s.blas[i]=RR._build(dev,d,spy.AccelerationStructureKind.bottom_level); s.first[i]=f; s.end=[f+nc,t+nw]; s.place(s.which,s.mats); dev.wait(); t3=time.perf_counter(); s.last=nc; return [(t1-t0)*1e3,(t2-t1)*1e3,(t3-t2)*1e3]
