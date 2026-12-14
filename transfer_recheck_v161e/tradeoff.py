from pathlib import Path
import runpy

if __name__=="__main__":
    runpy.run_path(str(Path.cwd().parent/"transfer_path_v161b"/"tradeoff.py"),run_name="__main__")
