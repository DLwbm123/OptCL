"""Apply the same paired evaluation rules, adding three matched external arms."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_stream_v382.analyze import main as analyze
from matrix_reference_v383 import records


def main():
    analyze(records)


if __name__=="__main__":
    main()
