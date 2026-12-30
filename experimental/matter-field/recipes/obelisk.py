"""The whole race with no arguments, for a workflow run. The scene is private, so it stays in a folder on that PC and only numbers are printed."""
import os,sys,runpy,glob; from pathlib import Path
here=Path(__file__).resolve().parent; root=here.parents[2]
for p in(root/'experimental/orrun-render/src',root/'src',here): sys.path.insert(0,str(p))
data=[os.environ['CORNER']] if os.environ.get('CORNER') else [str(Path(f).parent) for f in glob.glob('C:/Users/*/Cgen/*/recipe-test/corner.json')]
if not data: sys.exit('the corner is not on this PC')
os.environ['BRICKS']=data[0]+'/parts'; os.chdir(here); sys.argv=['run.py',data[0]+'/corner.json',*sys.argv[1:]]; runpy.run_path('run.py',run_name='__main__')
