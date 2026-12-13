from pathlib import Path
import runpy,sys
src=Path.cwd().parent/"transfer_step_v139"
sys.path.insert(0,str(src))
runpy.run_path(str(src/"train.py"),run_name="__main__")
