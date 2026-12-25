import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import os
import place_shots
code = place_shots.main(["start:old_ruin", "start:cave", "start:mountain_morning"])
sys.stdout.flush(); os._exit(1 if code else 0)
