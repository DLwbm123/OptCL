"""Load the exact previous native proposal and image adapters without copying old experiments."""
from pathlib import Path
import sys

root=Path(__file__).resolve().parent.parent
for name in ("transfer_matrix_v168","transfer_matrix_v167i"):
    sys.path.insert(0,str(root/name))
from history import (base,study,cfg,configure,basis,flat,mean_turn,state,tr,norm,dot,sq,
                     first_step,matrix_groups,auxiliaries)
from visions import ImageStep,initialize
from plane import factors,solve_both
from rule import spread
from allocation import mixture,pressure
from matrix import root as scalar
from signed import split,two_prices,distribute
from two_sides import unpack
from response_optimizer.cifar import Images,Sequence,epoch
from compare import inventory
