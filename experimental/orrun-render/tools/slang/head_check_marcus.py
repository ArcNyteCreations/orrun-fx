"""Real head skin check on the Marcus scan (Digital Reality Lab sample): head_check.py with HEAD_ASSET=marcus, for
slang-render.yml's cmd input (which passes no environment)."""

import os
import runpy
from pathlib import Path

os.environ.setdefault("HEAD_ASSET", "marcus")
os.environ.setdefault("HEAD_ONLY", "face34_bio,profile_bio,eyes_bio")  # scan-colour shots done (2026-12-18)
runpy.run_path(str(Path(__file__).with_name("head_check.py")), run_name="__main__")
