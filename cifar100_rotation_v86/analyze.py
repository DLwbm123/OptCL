from pathlib import Path
from statistics import mean
import json

here=Path(__file__).resolve().parent
out=here/"results"
read=lambda path:json.loads(path.read_text())
ref=read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
data={}
if (out/"first-direct.json").exists():
    first=read(out/"first-direct.json")
    interim=read(out/"intermediate-direct.json")
    assert all(x["checks"]==y["checks"] for x,y in zip(first["stages"],interim["stages"]))
    events=read(out/"intermediate.json")["events"]
    again=read(out/"recovery.json")["events"]
    assert events==again[:len(events)]
    f=[e["norm64"] for e in again if e["norm64"] is not None]
    print("clipping",len(events),len(again),again[0]["step"],max(f),len(again)-len(f))
for mode in ("midpoint","local","direct"):
    if mode=="direct" and (out/"repeat-direct.json").is_file():
        first=read(out/"first-direct.json")
        replay=read(out/"repeat-direct.json")
        assert 0<len(first["stages"])<=len(replay["stages"])<10
        assert not (out/"316100-direct.json").is_file()
        assert all(v==replay["matrices"][k][:len(v)] for k,v in first["matrices"].items())
        assert all(a["checks"]==b["checks"] for a,b in zip(first["stages"],replay["stages"]))
        data[mode]=dict(status="failed",first_completed=len(first["stages"]),
                        repeat_completed=len(replay["stages"]),metrics=None)
        continue
    obj=read(out/f"316100-{mode}.json")
    if mode=="direct" and (out/"first-direct.json").exists():
        assert all(x["checks"]==y["checks"] for x,y in zip(first["stages"],obj["stages"]))
    assert obj["split"]=="development" and len(obj["stages"])==10
    assert all(m[0]==ref["matrices"][k][0] for k,m in obj["matrices"].items())
    l=[x["turn"] for s in obj["stages"][1:] for x in s["checks"]]
    assert len(l)==135 and all(v["batches"]==36 for v in l)
    valid=[v for v in l if not v["fallback"]]
    data[mode]=dict(valid=len(valid),cert=max(v["cert"] for v in valid),
                    relative_norm_error=max(abs(v["relative_norm"]-1.) for v in valid),
                    cosine=mean(v["cosine"] for v in valid),worst_cosine=min(v["cosine"] for v in valid),
                    agreement=mean(v["native_guide"] for v in valid),
                    change=mean(v["relative_update"] for v in valid),
                    metrics=obj["endpoints"]["within"])
    print(mode,{k:v for k,v in data[mode].items() if k!="metrics"})
a=data["midpoint"]["metrics"]
b=ref["endpoints"]["within"]
d={k:a[k]-b[k] for k in a}
geometry=(data["midpoint"]["valid"]==135 and data["midpoint"]["cert"]<1.e-6 and
          data["midpoint"]["relative_norm_error"]<.005)
accuracy=d["acc"]>=.5 and d["aaa"]>0 and min(d["last"],d["plasticity"])>=-1.
learning=d["last"]>=2 and d["plasticity"]>=.5 and min(d["acc"],d["aaa"])>=-.3
net=(all(a[k]>data[m]["metrics"][k] for k in ("acc","aaa") for m in ("local","direct"))
     if data["direct"]["metrics"] is not None else None)
decision=dict(accuracy=accuracy,learning=learning,geometry=geometry,net=net,delta=d,
              qualifies=geometry and (accuracy or learning))
print(decision)
(out/"decision.json").write_text(json.dumps(dict(summary=data,**decision),indent=2)+"\n")
