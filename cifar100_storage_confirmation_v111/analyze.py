import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from cifar100_storage_v110.analyze import evaluate

evaluate(here)
