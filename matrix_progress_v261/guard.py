"""Run the shared watchdog from this working directory."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/"matrix_stream_v229"/"guard.py"),run_name="__main__")
