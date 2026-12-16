"""Paired unmasked scores and the later decomposition of class competition."""
import json
from pathlib import Path
from statistics import mean
import sys

here = Path(__file__).resolve().parent
output = here/"results"
prev = here.parent/"matrix_channel_response_v184"
ref = here.parent/"hundred_development_v181"
sys.path.insert(0,str(prev))
from switch import phases
from metrics import read,save,score,compare

schema = read(here/"checks.json")
dims = schema["dimensions"]
counts = schema["elements"]
size = {"total":4*sum(d*d for d in dims)}
size["signed"] = size["total"]+4*sum(counts)
assert size == dict(total=6979620,signed=52869924)
methods = ("total","signed")


def validate(s,method):
    j = s["stage"]
    if j<10:
        assert s["optimizer_history"]==size[method]
        assert [z["d"] for z in s["exposure"]]==dims
        assert [z["patches"] for z in s["exposure"]]==[4096]*20+[512]*2
        assert all(abs(z["mass"]-j)<1.e-4 for z in s["exposure"])
    else:
        assert s["optimizer_history"]==0 and not s["exposure"]
    if j==1:
        assert not s["constraints"]
        return
    c = s["checks"]
    assert 0<c["weight_ratio"]<=1.00001 and 0<=c["active"]<=1
    assert 0<c["retained"]<=1.00002 and c["violation"]>=-1.e-4
    schedule = s["lr"]+[[s["steps"],0.]]
    energy = sum((k-i)*(.002*r)**2 for (i,r),(k,_) in zip(schedule,schedule[1:]))
    for n,d,z in zip(counts,dims,s["constraints"],strict=True):
        assert z["element_count"]==n and z["d"]==d and 0<z["gain_sq"]<=1.00001
        assert abs(z["total_response"]-.03)<3e-6 and abs(z["energy"]-(j-1))<1e-4
        assert z["local"]>=-1.e-7
        assert abs(z["bound"]-energy*n*z["energy"]/z["price"]) < z["bound"]*1e-5+1.e-10
        if method=="signed":
            assert abs(z["local"]+z["mixed"]-z["change"])<1.e-7
            assert z["change"]<=z["bound"]*1.001+1.e-7


def diagnostic(raw, cells, table, logs, stages):
    label, seed = raw["rule"], raw["job"][3]
    whole, inside = {}, {}
    running = [0.]*len(dims)
    for s in raw["stages"]:
        t = s["stage"]
        assert len(s["within"])==len(s["all"])==t
        for j,(a,b) in enumerate(zip(s["all"],s["within"],strict=True),1):
            den = raw["info"]["tests"][j-1]
            assert 0<=a<=b<=1 and abs(b*den-round(b*den))<1.e-5
            whole[t,j] = 100*a
            inside[t,j] = 100*b
            cells.append(dict(method=label,seed=seed,stage=t,task=j,all=100*a,
                              within=100*b,cross=100*(b-a),n=den))
        c = s["checks"]
        stages.append(dict(method=label,seed=seed,stage=t,norm=c["mean"]["norm"],
                           cos=c["mean"]["gradient_cos"],weight_ratio=c.get("weight_ratio",1.),
                           active=c.get("active",0.),retained=c.get("retained",1.),exit_s=s["exit_s"]))
        for i,z in enumerate(s["constraints"]):
            row = dict(method=label,seed=seed,stage=t,matrix=i,local=z["local"],
                       price=z["price"]/z["energy"],bound=z["bound"],gain_sq=z["gain_sq"],
                       response=z["total_response"],change=z.get("change",""),cross=z.get("mixed",""))
            if label=="signed":
                running[i]+=z["change"]
                assert running[i]>=-1.e-5
            logs.append(row)
    for kind,grid in [("all",whole),("within",inside),("cross",{k:inside[k]-whole[k] for k in whole})]:
        table.append(dict(method=label,seed=seed,metric=kind,**phases(grid),
                          old=mean(grid[10,j] for j in range(1,10)),last=grid[10,10]))


def analyze():
    plan, prior, base = [read(p/"plan.json") for p in (here,prev,ref)]
    assert all(plan[k]==base[k]==prior[k] for k in
               ("source","partition","heldout","target","rate","tolerance","ap_gain"))
    assert all(plan[k]==prior[k] for k in ("jobs","radius","examples","patches","devices"))
    assert plan["rules"]==list(methods)*2
    paths = [output/f"run-{i}.json" for i in range(4)]
    assert all(p.exists() for p in paths)
    rows = [read(p) for p in paths]
    comparisons,cells,stages,logs,table = [],[],[],[],[]
    results,values,eligible = {},{},[]
    for offset,method in enumerate(methods):
        pairs = []
        for k in (0,2):
            i,j = 4+k,k+offset
            raw = rows[j]
            before = read(ref/"results"/f"run-{i}.json")
            channel = read(prev/"results"/f"run-{k}.json")
            assert raw["rule"]==method and channel["rule"]=="channel" and before["rule"]=="reference"
            assert before["job"]==base["jobs"][i] and raw["job"]==channel["job"]==plan["jobs"][j]
            assert raw["info"]==channel["info"] and raw["stages"][0]["all"]==channel["stages"][0]["all"]
            def prior_check(s):
                assert s["optimizer_history"]==(size["total"] if s["stage"]<10 else 0)
            x = score(channel,prior,k,[],3,"channel",4,"development",prior_check)
            y = score(raw,plan,j,[],3,method,4,"development",lambda s: validate(s,method))
            values[method,k]=y
            comparisons.append(dict(method=method,seed=y["seed"],
                                    **{p:y[p]-x[p] for p in ("ap","old","af","learn","last","first")}))
            diagnostic(raw,cells,table,logs,stages)
            pairs.append(((i,before,4),(j,raw,4)))
        dec = compare(here,3,pairs,"development",method+"-",method,lambda s:validate(s,method))
        delta = mean(v["ap"] for v in comparisons if v["method"]==method)
        if dec["passed"] and delta>1e-8:
            eligible.append((method,delta))
        results[method] = dec
    choice = eligible[0][0] if eligible else None
    if len(eligible)==2 and eligible[1][1]>eligible[0][1]+.5+1.e-8:
        choice = "signed"
    def diff(k):
        return [values["signed",i][k]-values["total",i][k] for i in (0,2)]
    checks = dict(both=all(d>1.e-8 for d in diff("ap")),old=mean(diff("old"))>1.e-8,
                  learn=mean(diff("learn"))>=-2.5-1.e-8,last=mean(diff("last"))>=-2.5-1.e-8)
    assert (len(logs),len(cells),len(stages),len(table))==(792,220,40,12)
    for method in methods:
        for kind in ("all","within","cross"):
            t=[x for x in table if x["method"]==method and x["metric"]==kind]
            assert len(t)==2
            table.append(dict(method=method,seed="mean",metric=kind,
                              **{k:mean(q[k] for q in t) for k in list(t[0])[3:]}))
    for f,data in (("boundary",cells),("switch",table),("stages",stages),
                   ("constraints",logs),("vs-channel",comparisons)):
        save(output,f,data)
    results.update(selection=choice,history_bytes=size,signed_checks=checks)
    (output/"decision.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print("selection",choice,"checks",checks)
    print(*[r.strip() for r in (output/"switch.csv").read_text().splitlines() if ",mean," in r],sep="\n")


if __name__=="__main__":
    analyze()
