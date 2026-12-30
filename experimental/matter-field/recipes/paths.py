"""Light paths through the corner with its real metals and glass, on three sides: recipes, race.slang's bricks, the app's bricks.
``Paths(side, corner)`` draws; the corner's private file holds finishes, lamps, strips and panes."""
import numpy as np, slangpy as spy, time; from orrunrender.slang import renderer as RR; from recipes import HERE, BUF
class Paths:
    def __init__(s,who,side,D,which,look=1):
        s.who,s.side,s.dev=who,side,side.dev; f=lambda a:s.dev.create_buffer(usage=BUF,data=np.ascontiguousarray(a,np.float32).reshape(-1).view(np.uint8)); s.D=D
        s.b=dict(looks=f(D['looks']),look_of=s.dev.create_buffer(usage=BUF,data=np.asarray([D['look_of'][w] for w in which],np.uint32).view(np.uint8)),lamps=f(D['lamps']),strips=f(D['strips']),panes=f(D['panes'] or [[0]*4]*2)); o=dict(WHO=str(who),SIDE='0',FAST='1',COUNT='0',PATHS='1',LOOK=str(look)); t=time.perf_counter()
        c=spy.SlangCompilerOptions(); c.include_paths=[HERE,HERE.parent,RR.HERE,*RR.graph_libs()]; c.defines=o; prog=s.dev.create_slang_session(c).load_program(str(HERE/'paths.slang'),['paths'])
        s.k=s.dev.create_compute_kernel(prog); s.compile=time.perf_counter()-t
    def view(s,e,look,fov,W,H,bounces=8):
        e=np.asarray(e,float); f=np.asarray(look,float)-e; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); q=lambda v:[*map(float,v),0.]
        s.v=dict(eye=q(e),fwd=q(f),right=q(r*a),up=q(u*a*H/W),sky=q(s.D['sky']),w=W,h=H,frame=0,bounces=bounces,nlamp=len(s.D['lamps']),nstrip=len(s.D['strips']),npane=len(s.D['panes'])//2,mode=0); s.film=s.dev.create_buffer(usage=BUF,data=np.zeros(W*H*4,np.float32).view(np.uint8)); s.n=0; return s
    def go(s,n,seed=0):
        """``n`` more light paths a pixel; the card's own time for each round in ms."""
        T=[]; q=s.dev.create_query_pool(type=spy.QueryType.timestamp,count=2)
        for k in range(n):
            s.v['frame']=seed+s.n; enc=s.dev.create_command_encoder(); enc.write_timestamp(q,0)
            with enc.begin_compute_pass() as pe:
                cur=spy.ShaderCursor(pe.bind_pipeline(s.k.pipeline)); cur['view']=s.v; cur['film']=s.film
                res={**s.b,**({**s.side.st,**s.side.res()} if s.who==0 else {**s.side.b,'tlas':s.side.tlas} if s.who==1 else {'R':s.side.p.r.res})}
                for a,b in res.items():
                    if cur.find_field(a).is_valid(): cur[a]=b
                pe.dispatch([(s.v['w']+7)//8*8,(s.v['h']+7)//8*8,1])
            enc.write_timestamp(q,1); s.dev.submit_command_buffer(enc.finish()); s.dev.wait(); a=q.get_timestamp_results(0,2); T.append((a[1]-a[0])*1e3); s.n+=1
        return T
    def picture(s): a=s.film.to_numpy().view(np.float32).reshape(s.v['h'],s.v['w'],4)/max(s.n,1); return a[...,:3].copy(),float(a[...,3].mean())
def tone(c,ex=1.): c=c*ex; c=c*(1+c/6)/(1+c); return (np.clip(c,0,1)**(1/2.2)*255+.5).astype(np.uint8)
