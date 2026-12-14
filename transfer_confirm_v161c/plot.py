from pathlib import Path
import runpy

if __name__=="__main__":
    runpy.run_path(str(Path.cwd().parent/"transfer_reserve_v161"/"plot.py"),run_name="__main__")
    runpy.run_path("stages.py",run_name="__main__")
