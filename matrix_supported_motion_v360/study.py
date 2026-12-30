"""Run exactly one frozen trajectory, or validate the schedule without importing CUDA."""
import json
import math
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parent
out = here / "results"
sys.path.insert(0, str(root))
from matrix_domains_v245.study import read, source

domains = {"art_painting": (11,164), "photo": (9,135), "cartoon": (12,188), "sketch": (20,313)}


def validate():
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    p = read(here/"plan.json")
    ref = read(root/"matrix_domain_directions_v333"/"plan.json")
    for k in ("source","phase","split","resolution","models","replay_owner","epochs",
              "tasks","rate","batch_size","graph","parameters","orders"):
        assert p[k] == ref[k], k
    assert p["version"]==360 and p["frozen"] and p["development_only"]
    assert p["seeds"]==[496711] and p["primary"]=="selected"
    assert p["controls"]==["selected","weights","no_tail"]
    assert (p["strength"],p["constant"],p["every"],p["history_rank"])==(30.,.1,10,32)
    jobs=[([4,m,o,s],r) for s in p["seeds"] for o in p["orders"]
          for m in range(2) for r in p["controls"]]
    assert list(zip(p["jobs"],p["rules"],strict=True))==jobs
    return p


def check_first(first, ref):
    # Compare realized statistics of independent first-domain runs. Never enter the optimizer.
    for k in ("total","hits","steps","nparam"):
        assert first[k] == ref[k], k
    a,b = first["checks"], ref["checks"]
    assert a["blocks"] == b["blocks"] and a["context"] == b["context"]
    def close(x,y):
        assert math.isclose(x,y,rel_tol=1.e-6,abs_tol=1.e-8), (x,y)
    for k,v in a["totals"].items():
        close(v,b["totals"][k])


def check_record(p,i,r,reference=None):
    phase,m,o,s = job = p["jobs"][i]
    rule = p["rules"][i]
    seq = list(domains)[::1 if o == 2 else -1]
    assert r["job"] == job and r["rule"] == rule and r["model"] == p["models"][m]
    assert (r["phase"],r["order"],r["seed"],r["sequence"]) == (phase,o,s,seq)
    for k in ("split","version","parameters"):
        assert r[k] == p[k]
    assert r["row"] == i and len(r["stages"]) == 4
    assert 0. < r["elapsed"] < math.inf
    for j,stage in enumerate(r["stages"]):
        a = stage["checks"]
        n = domains[seq[j]][0]*p["epochs"]
        assert stage["stage"] == j+1 and stage["steps"] == a["steps"] == a["min_steps"] == n
        assert a["blocks"] == (21,52)[m]
        assert a["totals"]["count"] == n*a["blocks"]
        assert a["totals"]["history"] == (n*a["blocks"] if j and rule != "no_tail" else 0)
        assert len(a["dual"]) == (0 if j else 1)
        assert all(math.isfinite(x) for x in a["totals"].values())
        assert stage["total"] == [domains[d][1] for d in seq[:j+1]]
        assert all(0<=h<=t for h,t in zip(stage["hits"],stage["total"],strict=True))
        assert len(a["fd"]) == (0 if rule in ("none","endpoint") else a["blocks"])
        if rule!="no_tail":
            assert all(x["supported_mass"]<=1.00001 for x in a["fd"])
    assert reference["job"]==job and reference["rule"]=="none"
    check_first(r["stages"][0],reference["stages"][0])
    if rule=="weights":
        prior=read(out/f"run-{i-1}.json")
        assert prior["rule"]=="selected" and prior["job"]==job
        for x,y in zip(r["stages"][0]["checks"]["fd"],prior["stages"][0]["checks"]["fd"],strict=True):
            for u,v in zip(x["weights"],y["weights"],strict=True):
                assert math.isclose(u,v,rel_tol=1.e-6,abs_tol=1.e-8)


def run(p,i):
    assert 0 <= i < len(p["jobs"])
    phase,m,o,seed = job = p["jobs"][i]
    kind, rule = p["models"][m], p["rules"][i]
    device = int(os.environ["DEVICE"])
    out.mkdir(exist_ok=True)
    dest = out/f"run-{i}.json"
    idx=(i//3)*6
    base=read(root/"matrix_path_response_v359"/"results"/f"run-{idx}.json")
    assert base["rule"]=="none" and base["job"]==job
    if dest.exists():
        check_record(p,i,read(dest),base)
        print("complete",i,flush=True)
        return
    import torch
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(p["memory_fraction"],0)
    assert str(torch.cuda.get_device_properties(0).uuid).lower() == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.chdir(source)
    sys.path.insert(0,str(source))
    from matrix_domain_transfer_v208.trial import Domains,model,cifar
    from matrix_supported_motion_v360.optimizer import Supported
    seq = Domains(p["split"],o)
    net = model(kind,seed)
    ids = tuple(map(id,net.parameters()))
    opt = Supported(net.parameters(),lr=p["rate"],arm=rule,
                   history_rank=p["history_rank"],every=p["every"],
                   constant=p["constant"],strength=p["strength"],**p["parameters"])

    class Step:
        def zero_grad(self):
            net.zero_grad(set_to_none=False)
        def step(self):
            opt.step(graph=p["graph"])

    step = Step()
    stages = []
    start = cifar.now()
    print("start",i,device,flush=True)
    for t in range(p["tasks"]):
        seq.enter(t)
        assert tuple(map(id,net.parameters())) == ids
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        initial = net.fc.weight.detach().clone()
        before = cifar.now()
        for ep in range(p["epochs"]):
            seq.epoch(net,step,t,seed,ep)
        elapsed = cifar.now()-before
        assert not torch.equal(initial,net.fc.weight)
        del initial,seq.current
        boundary = cifar.now()
        stats = opt.finish_task()
        switch = cifar.now()-boundary
        blocks=stats.pop("allocation")
        stats["displacement_sq"]=sum(x["energy"] for x in blocks)
        stats["scales"]=[x["scale"] for x in blocks]
        if base and not t:
            assert stats["scales"]==base["stages"][0]["checks"]["scales"]
        assert stats["steps"] == stats["min_steps"] == seq.steps*p["epochs"]
        peak = torch.cuda.max_memory_allocated()
        net.zero_grad(set_to_none=True)
        ev = seq.evaluate(net,t)
        stage = dict(stage=t+1,loop=elapsed,switch=switch,peak=peak,steps=stats["steps"],
                     nparam=sum(q.numel() for q in net.parameters()),
                     state=stats["history_bytes"],checks=stats,**ev)
        if not t and base:
            check_first(stage,base["stages"][0])
        stages.append(stage)
        print("counts",i,t+1,ev["hits"],ev["total"],round(elapsed,2),flush=True)
    result = dict(row=i,job=job,model=kind,device=device,split=seq.split,order=o,seed=seed,phase=phase,
                  rule=rule,sequence=seq.names,parameters=p["parameters"],version=p["version"],
                  elapsed=cifar.now()-start,stages=stages)
    try:
        check_record(p,i,result,base)
    except Exception:
        dest.with_suffix(".failed").write_text(json.dumps(result))
        raise
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dest)
    print("done",i,round(result["elapsed"],2),flush=True)


if __name__ == "__main__":
    plan = validate()
    if os.getenv("JOB") == "run":
        run(plan,int(os.environ["ROW"]))
    else:
        print(len(plan["jobs"]),"declared runs")
