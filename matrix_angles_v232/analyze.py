"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report

if __name__ == "__main__":
    from matrix_split_v230.geometry import readout
    report(here)
    readout(here)
