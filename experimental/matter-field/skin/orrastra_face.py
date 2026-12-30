"""The same face, soft light and camera in Orrastra's own film renderer, for the workflow's cmd (no arguments): the skin as Orrastra makes it from a scan
("bio": melanin and blood fitted to the scan's colours; "scan": the scan's colours with a random walk), linear pictures into recipe-test/skin. Prints numbers only."""
import glob,os,pathlib,sys,time,tempfile; H=pathlib.Path(__file__).resolve().parent; T=H.parents[2]; os.environ['HEAD_ASSET']='scanstore'
sys.path[:0]=[str(T/'experimental/orrun-render/src'),str(T/'src'),str(T/'experimental/orrun-render/tools/slang')]
import numpy as np,head_check as HC; from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from orrunfx.unified import colour as CO; CO.read_image=lambda p:np.asarray(Image.open(p).convert('RGB'))
from orrunrender.principled import Principled; from orrunrender.scene import Camera,Scene; from orrunrender.skin import SkinParams; from orrunrender.slang.film import FilmRenderer
TEST=os.environ.get('FACE_TEST'); SCAN=pathlib.Path(TEST or glob.glob('C:/Users/*/Cgen/head-scans/scanstore')[0]); OUT=os.environ.get('FACE_OUT') or os.path.join(glob.glob('C:/Users/*/Cgen/*/recipe-test')[0],'skin'); W,N,STEP,EYE=(200,8,10.,.4) if TEST else (1080,512,3.,.1)
say=lambda *a:print('FACE',*a,flush=True); tmp=pathlib.Path(tempfile.mkdtemp()); t0=time.time(); g=HC.scanstore_gltf(SCAN,HC.WORK/'scanstore'); say('files',round(time.time()-t0,1),'s')
Z=lambda v:np.stack([np.asarray(v)[...,0],-np.asarray(v)[...,2],np.asarray(v)[...,1]],-1)      # Y up to Z up
part=lambda n:(lambda z:(Z(np.asarray(z['v'],float)),np.asarray(z['t'])))(np.load(g.parent/n)); hair,glass=part('hair.npz'),part('glass.npz')
eyes=HC.cached_store(f'face-eyes-{EYE}',lambda:HC.head_store(g.parent/'eyes.gltf','scan',1.,log=lambda s:None,cell_mm=EYE,label='eyes'),tmp); say('eyes',round(time.time()-t0,1),'s')
heads={}
def head(k):
    if k not in heads: heads[k]=HC.cached_store(f'face-{k}-{STEP}',lambda:HC.head_store(g,k,STEP,log=lambda s:say(s)),tmp); say('head',k,round(time.time()-t0,1),'s')
    return heads[k]
def quat(x,y,z):
    m=np.stack([x,y,z],1); from scipy.spatial.transform import Rotation as R; q=R.from_matrix(m).as_quat(); return (q[3],q[0],q[1],q[2])
def scene(k,frame,mat):
    a=-np.radians(42)*np.cos(np.pi*frame/96); R=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]]); pv=np.array([0,.27,0]); P=lambda v:R@(np.asarray(v,float)-pv)+pv      # as face.py: the head stays, camera and light turn
    at=np.array([0,.283,.055]); eye=at+1.5*np.array([0,.03,1.]); az,el=np.radians(-42),np.radians(27); n=np.array([np.sin(az)*np.cos(el),np.sin(el),np.cos(az)*np.cos(el)]); x=np.cross([0,1.,0],n); x/=np.linalg.norm(x); y=np.cross(n,x)
    s=Scene(camera=Camera(position=tuple(Z(P(eye))),target=tuple(Z(P(at))),up=(0,0,1.),fov_deg=float(np.degrees(2*np.arctan(.125/1.5))),width=W,height=W),max_bounces=12,environment=tuple(np.array([.8,.9,1.1])*.05))
    s.add_lamp('area',power=float(13*.85*np.pi*.84*1.1),color=(1.,.93,.84),position=tuple(Z(P(at+n*1.25))),size=(.84,1.1),rotation=quat(Z(R@x),Z(R@y),Z(R@n)))
    m=s.add_material(albedo=(.8,.6,.5),subsurface=1.,**mat); s.add_field('head',head(k),m)
    s.add_mesh('brows',*hair,s.add_material(albedo=(.05,.032,.022),name='brows',bsdf=Principled(roughness=.35,ior=1.55))); s.add_field('eyes',eyes,s.add_material(albedo=(.8,.8,.8),name='eyes',bsdf=Principled(roughness=.35,ior=1.38)))
    s.add_mesh('cornea',*glass,s.add_material(albedo=(1.,1.,1.),name='cornea',bsdf=Principled(roughness=.02,ior=1.376,transmission_weight=1.,thin_walled=True))); return s
PR=Principled(roughness=.45,ior=1.44,coat_weight=.25,coat_roughness=.3,coat_ior=1.44)
NEAR=dict(subsurface_radius=(1.6e-3,.62e-3,.32e-3)); CASES=[('scan','scan',dict(subsurface_radius=(3.67e-3,1.37e-3,.68e-3),bsdf=PR)),('near','scan',dict(NEAR,bsdf=PR)),('dry','scan',dict(NEAR,bsdf=Principled(roughness=.45,ior=1.4))),('bio','bio',dict(skin=SkinParams(),bsdf=PR))]
os.makedirs(OUT,exist_ok=True)
for name,k,mat in CASES:
    for frame in(28,72):
        t=time.time(); r=FilmRenderer(scene(k,frame,mat))
        try: r.render(N,seed=1,chunk=8); a=np.asarray(r.image('srgb'),np.float32)
        finally: r.close()
        np.save(f'{OUT}/ours_{name}_{frame:03d}.npy',a); say(name,frame,round(time.time()-t,1),'s','mean',np.nan_to_num(a).mean((0,1))[:3].round(4))
os._exit(0)
