"""Unmodified v159c experiment with the independent replication's working directory."""
from pathlib import Path
import runpy
import sys

if __name__=="__main__":
    source=Path(__file__).resolve().parent.parent/"transfer_joint_v159c"
    sys.path.insert(0,str(source))
    runpy.run_path(str(source/"train.py"),run_name="__main__")
