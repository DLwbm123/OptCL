"""Use the identical plotting rules for the two experiments."""
from pathlib import Path
import importlib.util
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("drawing",here.parent/"matrix_policy_transfer_v349"/"figure.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if __name__=="__main__":
    module.make(here)
