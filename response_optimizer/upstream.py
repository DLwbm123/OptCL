"""Use the frozen v16 factory with the same current-head view as v36."""
from pathlib import Path
import sys
import os
from .cifar import BASE, OUT


def load(deterministic=False):
    sys.path.insert(0,str(BASE))
    before = Path.cwd()
    try:
        os.chdir(BASE)
        if (BASE/"worker.py").is_file():
            import worker as upstream
        else:
            import job as upstream
    finally:
        os.chdir(before)
    sys.path.insert(0,str(OUT.parent/"cifar100_reference_v36"))
    from adapter import Reference

    def reference(model, group, arm, books):
        assert arm in ("fogo","muon")
        return Reference(model,group,arm,books,upstream,deterministic=deterministic and arm=="fogo")
    return reference
