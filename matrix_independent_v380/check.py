"""Protocol, upstream gate, integer counts and optimizer-state invariants."""
import json
import math
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
archive=here.parent/"visual_benchmark_v170"
out=here/"results"
arms=("continuous","response","restart","fogo")
source="59a769f53c781c7ce5351551b1a4e948f6ca1619"


def load(path):
    return json.loads(path.read_text())


def validate():
    plan=load(here/"plan.json")
    assert __debug__ and plan["version"]==380 and plan["frozen"]
    assert plan["source"]==source==load(archive/"plan.json")["source"]
    assert plan["rule_revision"]=="2b4ec603f886633fe5c784be6c91a7aaf0cb66a6"
    assert plan["dataset"]=="Office-Home" and plan["archive_bytes"]==1132166928
    assert plan["labels"]==65 and plan["model"]=="ResNet-18"
    assert plan["required_gate"]=="matrix_alignment_v379"
    assert plan["method"]=="ResponseAdam" and plan["gain"]==.05395185521001596
    assert plan["lr"]==.00005 and plan["sketch_seed"]==0 and plan["clip"]==1
    assert plan["epochs"]==15 and plan["batch_size"]==32 and plan["resolution"]==224
    assert plan["precision"]=="FP32" and plan["seeds"]==[0,1]
    assert plan["max_seconds"]==43200 and plan["cap_bytes"]==9_000_000_000
    assert plan["device"]==4 and plan["memory_fraction"]==.10
    assert plan["primary"]==["response","continuous"] and plan["secondary"]==["response","fogo"]
    assert plan["typical_minimum_pp"]==1
    ds=plan["domains"]
    assert ds==["Real World","Art","Clipart","Product"]
    assert plan["orders"]==[ds[k:]+ds[:k] for k in [0,1,3]]
    assert plan["jobs"]==[[j//2,j%2,arms[(j+d)%4]] for j in range(6) for d in range(4)]
    return plan


def prerequisite():
    """Do not prepare or train on new data until the entire previous study is valid."""
    sys.path.insert(0,str(here.parent))
    from matrix_alignment_v379 import check as prev
    p=prev.validate()
    assert len(list(prev.out.glob("run-*.json")))==18
    scores={}
    for i,(o,s,arm) in enumerate(p["jobs"]):
        r=prev.verify(i,prev.out/f"run-{i}.json",p)
        grid=prev.cells(r,p,o,s,arm)
        scores[o,s,arm]=mean(100*grid[3,j][0]/grid[3,j][1] for j in range(4))
    ds=[mean(scores[o,s,"response"]-scores[o,s,"continuous"] for o in range(3))
        for s in p["seeds"]]
    assert min(ds)>0 and mean(ds)>=1.0, "independent experiment not authorized by previous results"
    return {"seeds":ds,"delta":mean(ds)}


def hits(r):
    sizes=r["info"]["tests"]
    domain=[round(a*n) for a,n in zip(r["stages"][-1]["all"],sizes)]
    joint=round(r["metrics"]["final/acc_full"]*sum(sizes))
    return domain,joint


def validate_readout(r):
    # The trainer calls test_task() per domain, then test(full=True) on one concatenation.
    m=r["metrics"]
    sizes=r["info"]["tests"]
    n=sum(sizes)
    per,full=hits(r)
    assert 0<=full<=n and abs(full/n-m["final/acc_full"])<1.e-7
    for j,k in enumerate(per):
        assert abs(k/sizes[j]-m["final/acc_t"+str(j)])<1.e-7
    if sum(per)==full and "readout_check" not in r:
        return
    d=r["readout_check"]
    assert d["n"]==n and d["split_hits"]==per and d["combined_hits"]==full
    assert d["gains"]-d["losses"]==full-sum(per)
    assert 0<=d["gains"]+d["losses"]<=d["changed_predictions"]<=n
    assert 0<=d["changed_batch_sizes"]<=d["changed_predictions"]
    assert d["max_flip_excess"]<=1.e-7
    assert 0<=d["max_logit_error"] and math.isfinite(d["max_logit_error"])
    flags=r["precision_check"]
    assert flags["deterministic"] and not flags["matmul_tf32"] and flags["conv_tf32"]
    within=d["max_logit_error"]<=1.e-4*max(1.,d["max_abs_logit"])
    assert flags["native_within"]==within
    # Preserve a failed native precision check. Require both interventions to explain it.
    for name in ("strict","padded"):
        v=flags[name]
        assert v["n"]==n and len(v["split_hits"])==4
        assert v["max_flip_excess"]<=1.e-7
        assert 0<=v["max_logit_error"]<=1.e-4*max(1.,v["max_abs_logit"])
        assert v["combined_hits"]-sum(v["split_hits"])==v["gains"]-v["losses"]
        if name=="padded":
            assert v["changed_predictions"]==0 and v["changed_batch_sizes"]==0
        if not within:
            assert v["max_logit_error"]<d["max_logit_error"]


def check_repeat(a,b):
    for k in ("job","rule","info","row","gpu","version","dataset","profile","metrics"):
        assert a[k]==b[k],k
    for u,v in zip(a["stages"],b["stages"]):
        for k in ("stage","all","steps","rates","epochs","start_step","end_step","tick"):
            assert u[k]==v[k],k


def cells(r,plan,order,seed,arm):
    assert r["job"]==[0,0,order,seed,int(arm!="fogo")]
    assert r["rule"]==arm and r["dataset"]==plan["dataset"]
    info=r["info"]
    assert info["sequence"]==plan["orders"][order]
    assert len(info["tests"])==len(info["train"])==len(r["stages"])==4
    assert len(info["by_class"])==4
    assert all(len(g)==65 for g in info["by_class"])
    assert 15000<=sum(info["tests"])+sum(info["train"])<=16000
    assert math.isfinite(r["elapsed"]) and r["elapsed"]>0
    step=0
    grid={}
    for t,row in enumerate(r["stages"]):
        freq=info["by_class"][t]
        assert all(isinstance(f,int) and f>=2 for f in freq)
        assert info["tests"][t]==sum(max(1,int(round(.2*f))) for f in freq)
        assert info["train"][t]+info["tests"][t]==sum(freq)
        assert row["stage"]==t+1 and row["epochs"]==15 and len(row["all"])==t+1
        assert row["steps"]==15*((info["train"][t]+31)//32)
        assert row["peak"]>0 and row["secs"]>0 and row["history"]>0
        assert row["params"]==11209857 and row["objects"]==62
        assert row["rows_updated"]==65 and row["head_min_motion"]>0
        assert 0<row["first_norm"]<=1.001 and 0<row["head_norm"]<=1.001
        assert row["rates"]==([5.e-5,5.e-5,5.e-6] if arm=="fogo" else [5.e-5])
        if arm=="fogo":
            assert r["profile"]=="default" and row["head_group"]==1
        else:
            start=0 if arm=="restart" else step
            assert row["start_step"]==start and row["end_step"]==start+row["steps"]
            assert 0<=row["gram"]<.001 and row["head_group"]==0
            assert row["tick"]==(row["end_step"] if arm=="response" else None)
        step+=row["steps"]
        for j,a in enumerate(row["all"]):
            n=info["tests"][j]
            h=round(a*n)
            assert 0<=h<=n and abs(h/n-a)<1.e-7
            grid[t,j]=h,n
    final=[grid[3,j][0]/grid[3,j][1]for j in range(4)]
    m=r["metrics"]
    assert abs(mean(final)-m["cl/avg_acc"])<1.e-7
    assert abs(mean(final)-r["stages"][-1]["ap"])<1.e-7
    validate_readout(r)
    af=[]
    for j in range(3):
        best=m[f"final/best_ever_t{j}"]
        assert max(grid[t,j][0]/grid[t,j][1] for t in range(j,4))<=best+1.e-7 and best<=1
        af.append(best-final[j])
        assert abs(af[-1]-m[f"final/forgetting_t{j}"])<1.e-7
    assert abs(mean(af)-m["cl/forgetting"])<1.e-7 and abs(mean(af)-r["stages"][-1]["af"])<1.e-7
    return grid


def verify(i,path,p=None):
    p=p or validate()
    order,seed,arm=p["jobs"][i]
    r=load(path)
    assert r["version"]==380 and r["row"]==i and r["gpu"]==p["device"]
    cells(r,p,order,seed,arm)
    # Only the interrupted first execution had a separate recovery record.
    if i==1 and any((out/f"{tag}-1.json").exists() for tag in ("original","repeat","precision")):
        original=load(out/"original-1.json")
        repeat=load(out/"repeat-1.json")
        check_repeat(original,repeat)
        precision=load(out/"precision-1.json")
        check_repeat(original,precision)
        assert repeat["readout_check"]==precision["readout_check"]
        assert r=={**original,"readout_check":repeat["readout_check"],
                  "precision_check":precision["precision_check"]}
    for j in range(i-i%4,i):
        prev=load(out/f"run-{j}.json")
        assert r["info"]==prev["info"]
        u,v=prev["stages"][0],r["stages"][0]
        if "fogo" not in (prev["rule"],arm):
            for k in ("first_norm","head_norm"):
                assert math.isclose(u[k],v[k],rel_tol=1.e-6,abs_tol=1.e-7)
            if "response" not in (prev["rule"],arm):
                assert u["all"]==v["all"],"plain Adam differs before first reset"
    return r
