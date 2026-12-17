from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"class_ten_radius_v224"))
from driver import numeric

if __name__=="__main__":
    numeric(here)
