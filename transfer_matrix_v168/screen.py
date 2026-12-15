"""Run the prespecified two-stream selection after all E trials are available."""
import json
from analyze import load,table,out
from contrast import paired,summary


def qualify(v):
    ok=(v["n"]==v["acc_wins"]==v["old_wins"]==2 and v["acc"]>=2-1e-8 and
        v["early"]>=1-1e-8 and v["old_early_local"]>1e-8 and v["af"]<-1e-8)
    shortfall=sum(max(0.,-1-v[k]) for k in ("plastic","last"))
    return ok,shortfall


def screen():
    load(4)
    candidates=[(4,16,18),(4,19,2),(4,17,16),(3,13,20),(2,9,11),(2,10,2)]
    data=[]
    for n,a,control in candidates:
        x=summary(paired(n,a,0,2))
        ok,loss=qualify(x)
        data.append(dict(source=n,arm=a,control=control,keep=int(ok),shortfall=loss,
                         **{k:x[k] for k in ("acc","old","af","early","old_early_local","plastic","last",
                                            "acc_wins","old_wins")}))
    feasible=[r for r in data if r["keep"]]
    if data[0]["keep"] and data[0]["shortfall"]<1e-8:
        chosen=data[0]
    elif feasible:
        chosen=min(feasible,key=lambda r:(round(r["shortfall"],7),-r["acc"]))
    else:
        chosen=None
    for r in data:
        r["selected"]=int(chosen is r)
    table(out/"selection-4.csv",data)
    if (out.parent/"phase5.json").exists():
        cfg=json.loads((out.parent/"phase5.json").read_text())
        assert chosen and cfg["primary"]==chosen["arm"]
        assert set(map(int,cfg["arms"]))=={0,99,chosen["arm"],chosen["control"]}
        assert cfg["confirmation"]
        for a in (chosen["arm"],chosen["control"]):
            if a==2:
                ref=2
            else:
                ref=next(phase for phase in (2,3,4)
                         if str(a) in json.loads((out.parent/f"phase{phase}.json").read_text())["arms"])
            prior=json.loads((out.parent/f"phase{ref}.json").read_text())["arms"][str(a)]
            assert prior==cfg["arms"][str(a)]
    return chosen


if __name__=="__main__":
    print(screen())
