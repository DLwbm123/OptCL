from pathlib import Path
import sys

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.engine import run
from response_optimizer.upstream import load

if __name__=="__main__":
    run([(42,316100)],["lifted"],reference=load())
