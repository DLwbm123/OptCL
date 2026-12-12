from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd().parent))
from response_optimizer.engine import run

if __name__=="__main__":
    run([(42, 316100)], ["block"])
    pairs = [(4300+i, 319100+i) for i in range(1, 7)]
    run(pairs, ["frozen", "block", "vector", "scalar", "constant", "adam"])
