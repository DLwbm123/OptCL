"""Inject only the proposal operator in the locked v166f runner."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166f"))
import runner
from paths import Intervention


if __name__ == "__main__":
    runner.Allocation = Intervention
    runner.run()
