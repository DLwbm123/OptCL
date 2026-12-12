"""Each trajectory has a fresh history of convolutional class means."""
import sys
from pathlib import Path
sys.path[:0]=[str(Path.cwd().parent),str(Path(__file__).resolve().parent)]
from cifar100_geometry_v94.run import main
from refine import factory

if __name__=="__main__":
    main(factory())
