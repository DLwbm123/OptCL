"""Apply the same two-dataset evaluation rules, adding three matched external arms."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_stream_v382.analyze import main
from matrix_reference_v383 import records


if __name__=="__main__":
    main(records)
