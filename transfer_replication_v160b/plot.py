from pathlib import Path
import runpy

if __name__=="__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1]/"transfer_competition_v160"/"plot.py"),run_name="__main__")
