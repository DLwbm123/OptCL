"""Keep the frozen training and audit functions. Change the discrete solve only."""
from pathlib import Path
import sys
from functools import partial
import runpy

previous=Path(__file__).resolve().parent.parent/"transfer_recovery_v158b"
sys.path.insert(0,str(previous))
prior=runpy.run_path(str(previous/"train.py"))
from integer import refine


def run(i,cfg):
    selector=partial(prior["select"],polish=refine)
    return prior["shared"]["run"](i,cfg,select=selector,audit=prior["held"])


if __name__=="__main__":
    prior["source"]["execute"](run)
