from pathlib import Path
import runpy

root = Path(__file__).resolve().parent.parent
runpy.run_path(str(root/"transfer_matrix_v167"/"analyze.py"),run_name="__main__")
runpy.run_path(str(root/"transfer_matrix_v167"/"plot.py"),run_name="__main__")
