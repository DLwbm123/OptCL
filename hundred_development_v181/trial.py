"""CIFAR-100 development study, one fresh process per row."""
from pathlib import Path
import sys
from development import setup

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"cifar_transfer_v180"))
from shared import execute

if __name__ == "__main__":
    execute(here, setup)
