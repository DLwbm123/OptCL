from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"class_replay_pair_v220"))
from paired import compare


def analyze():
    return compare(here,"hundred_development_v181","transfer",1800)


if __name__=="__main__":
    analyze()
