"""Reuse the guard with a fixed GPU and a hard deadline, reading this plan."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1]/"matrix_instruction_retention_v341"/"guard.py"),run_name="__main__")
