import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parent))
from cifar100_storage_v110.run import main

if __name__=="__main__":
    main()
