"""The face turning, living skin and painted, for the workflow's cmd (a script without arguments), into recipe-test/skin on the PC. Prints numbers only."""
import glob,os,pathlib,sys,time; H=pathlib.Path(__file__).resolve().parent; T=H.parents[2]
sys.path[:0]=[str(T/'experimental/orrun-render/src'),str(T/'src'),str(H)]
from face import Face,tone,save,TOTAL
out=os.path.join(glob.glob('C:/Users/*/Cgen/*/recipe-test')[0],'skin'); os.makedirs(out,exist_ok=True); K=Face(glob.glob('C:/Users/*/Cgen/head-scans/scanstore')[0]); W=1440
for look,m in((0,1152),(1,384)):
    t=time.time()
    for k in range(TOTAL): save(f'{out}/fine{look}_{k:03d}.png',tone(K.draw(k,W,W,m,look)))
    print('SKIN look',look,m,'a pixel',round(time.time()-t,1),'s',flush=True)
os._exit(0)
