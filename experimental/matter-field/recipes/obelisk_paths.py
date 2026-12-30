"""race_paths.py with no arguments, for a workflow run; see obelisk.py. The scene stays in its folder on that PC."""
import os,sys,glob,subprocess; from pathlib import Path
here=Path(__file__).resolve().parent; root=here.parents[2]; os.environ['PYTHONPATH']=os.pathsep.join(map(str,(root/'experimental/orrun-render/src',root/'src',here)))
data=[os.environ['CORNER']] if os.environ.get('CORNER') else [str(Path(f).parent) for f in glob.glob('C:/Users/*/Cgen/*/recipe-test/corner_glass.json')]
if not data: sys.exit('the corner is not on this PC')
sys.exit(subprocess.run([sys.executable,str(here/'race_paths.py'),data[0],*sys.argv[1:]],cwd=here).returncode)
