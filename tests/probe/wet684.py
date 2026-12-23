import sys, numpy as np
sys.path[:0] = ["tests/coupling", "tests"]
import test_material_in_water as T
from orrunfx.simkit import device
print("RES card", device.sim_device().info.adapter_name)
H,G=T.H,T.G; orig=T.mpm_tank; C=T.MpmCore
def setup(app):
    def tank(sc,mu):
        b=orig(sc,mu,0.04) if app else orig(sc,mu); b[:,19]=1.0; return b
    T.mpm_tank=tank; T.MpmCore=(lambda o,*a,**k: C((-0.12,)*3,*a,**k)) if app else C
def go(name, secs, wet=True):
    if wet: s,w,ex=T.wet_bed(); d=s.n*s.mats[0,4]*ex.smats[0,0]*1000*G
    else: s=T.material("sand",T.seed_box((0,0,0),(.48,.32,.16),.02,1),.04,hi=(.48,.32,1.0))[0]; d=0.0
    W=s.n*s.mats[0,3]*G; F=[]; A=[]
    for f in range(round(secs/H)):
        s.run(H)
        A.append(s.box_impulses()[:,2]/-H)
        if wet: ex.material_ran(H); ex.step(s,w,H)
        if f%60==59 or f==149:
            a=np.array(A[-30:]).mean(0); L=(ex.acc[:,2].mean()*s.n*s.mats[0,3]) if wet else 0
            print(f"RES {name} {f+1:3d} floor {a[0]:.1f} walls {a[1:].sum():+.1f} all {a.sum():.1f} should {W-d:.1f} (weight-lift now {W-L:.1f}) biggest step {np.abs(np.diff(np.array(A[-60:]).sum(1))).max():.2f} low {s.read('x')[:,2].min():.4f}",flush=True)
S=float(sys.argv[1])
setup(True); go("dry, app tank",2,False); go("wet, app tank",S)
setup(False); go("wet, test tank",S)
