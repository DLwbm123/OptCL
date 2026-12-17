"""Compare both complete development streams to archived matched controls."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
previous=here.parent/"hundred_development_v181"
out=here/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save,score,compare


def verify(s):
    z=s["checks"]
    assert z["gradient_only"] and z["blocks"]==6 and z["mean"]["uphill"]==0
    assert abs(z["scale"]-67**(-.5))<1.e-9
    assert s["history_step"]==s["selected_step"]<=s["steps"]
    assert s["optimizer_history"]==4*sum(q["columns"]*q["matrices"] for q in s["profiles"])
    assert all(0<q["norm"]<=s["stage"]+1.e-4 for q in s["profiles"])
    if s["stage"]>1:
        assert z["negative"]<1.e-4 and z["violation"]<1.e-4
        assert len(z["parts"])==6
        for a in z["parts"]:
            assert 0<=a["coherence"]<=1 and 0<=a["target"]<=z["scale"]+1.e-6
            assert -1.e-5<=a["main"]<=1.00001 and a["after"]>=a["target"]-a["zero"]-1.e-4


def analyze():
    plan=read(here/"plan.json")
    cfg=read(previous/"plan.json")
    assert plan["rules"]==["drift","drift"] and plan["replay_owner"]=="none"
    assert all(plan[k]==cfg[k] for k in ("partition","heldout","source","rate","target","ap_gain","tolerance"))
    data=[read(out/f"run-{i}.json") for i in range(2)]
    pairs,comparisons=[],[]
    for j,(i,k,x) in enumerate(zip(plan["baseline"],plan["uniform"],data,strict=True)):
        g=read(previous/"results"/f"run-{i}.json")
        u=read(previous/"results"/f"run-{k}.json")
        assert x["rule"]=="drift" and x["job"]==u["job"]==plan["jobs"][j]
        assert all(x["stages"][0][key]==u["stages"][0][key]
                   for key in ("all","masked","steps","selected_step","selected_epoch","lr"))
        assert g["info"]==x["info"]==u["info"]
        a=score(x,plan,j,[],2,"drift",4,"development",verify)
        b=score(u,cfg,k,[],2,"rms",4,"development")
        comparisons.append(dict(seed=a["seed"],**{q:a[q]-b[q] for q in
                                ("ap","af","old","learn","last","first","steps")}))
        pairs.append(((i,g,4),(j,x,4)))
    save(out,"vs-uniform",comparisons)
    compare(here,2,pairs,"development","","drift",verify)


if __name__=="__main__":
    analyze()
