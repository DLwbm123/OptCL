"""Initial, reference, geometry and conditional-solver consistency checks."""
import json
from pathlib import Path
import runpy
import sys
import math
import torch
from alloc import restricted,NEW,OLD,coefficients

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_path_v161b"))
sys.path.insert(0,str(root/"transfer_competition_v160"))
import orbit
from solver import normalize


def numerical(cfg):
    dev="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1614)
    def atom(i,j):
        x=torch.zeros((1,4,4),dtype=torch.float64,device=dev)
        x[0,i,j]=2.**-.5
        return orbit.skew(x)*2
    a,b=atom(0,1),atom(1,2)
    # max <a,d> subject to <(b-a)/sqrt(2),d> >= -s
    # The optimum is (s+sqrt(1-s^2))/sqrt(2) for 0<=s<=1/sqrt(2).
    r=math.radians(15)
    tests=[]
    for s in [0.,.25,.5,1.]:
        terms={name:a for name in NEW}
        terms.update({name:(b-a)/math.sqrt(2) for name in OLD})
        joint,proof=orbit.common(terms)
        k,cert=restricted(terms,r,{name:r*s for name in OLD},proof["lower"],cfg)
        exact=1. if s>=2**-.5 else (s+math.sqrt(1-s*s))/math.sqrt(2.)
        assert k is not None and abs(cert["lower"]-exact)<1.e-6
        tests.append(cert["lower"])
    assert min(b-a for a,b in zip(tests,tests[1:]))>0
    count=0
    for i in range(10):
        terms={key:orbit.skew(torch.randn(13,7,7,device=dev,dtype=torch.float64)) for key in NEW+OLD}
        joint,proof=orbit.common(terms)
        minimum=min(proof["derivative"][key] for key in NEW)
        free,cert=restricted(terms,r,{name:float(i)/10 for name in OLD},minimum,cfg)
        assert free is not None
        x,scales=normalize(terms)
        for p in cfg["blend"]:
            k=(1-p)*joint+p*free
            actual=(x*k).flatten(1).sum(1)
            assert float(k.flatten(1).norm(dim=1).max())<=1.+1.e-9
            predicted=coefficients(proof,cert,p)
            assert abs(float(actual[:4].min())-predicted)<1.e-7
            assert predicted>=minimum-cfg["gap_tolerance"]
            assert all(float(actual[j])>=cert["floors"][s]-cfg["slack_tolerance"] for j,s in enumerate(OLD,4))
            count+=1
    print("analytic",*[round(v,6) for v in tests],"mixtures",count)


if __name__=="__main__":
    cfg=json.loads(Path("lock.json").read_text())
    assert cfg["blend"]==[1.,.5,.25]
    assert list(cfg["goals"]["budget"])==list(OLD+NEW)
    if cfg.get("match"):
        prev=json.loads((root/cfg["match"]/"lock.json").read_text())
        assert cfg["pairs"]==prev["pairs"] and cfg["tilts"]==prev["tilts"]
    numerical(cfg)
    runpy.run_path(str(root/"transfer_path_v161b"/"check.py"),run_name="__main__")
