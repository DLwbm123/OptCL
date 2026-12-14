from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent.parent/"transfer_matrix_v163"/"guard.py"),run_name="__main__")
