import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import os
import place_shots
code = place_shots.main(["start:night_lake", "start:old_ruin", "start:cave", "start:cottage_interior", "light:god_rays", "light:stage_beams", "light:scifi_hangar", "light:stormy"])
sys.stdout.flush(); os._exit(1 if code else 0)
