"""Inherit the same clock and resource guard. Read the plan in this directory."""
from pathlib import Path
import runpy
runpy.run_path(str(Path("..")/"matrix_trajectory_v226"/"guard.py"),run_name="__main__")
