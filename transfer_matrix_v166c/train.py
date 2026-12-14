from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166"))
from engine import run, cfg
from rule import Rule

if __name__ == "__main__":
    assert cfg["external"] == ["muon"] and len(cfg["pairs"]) == 24
    run(Rule)
