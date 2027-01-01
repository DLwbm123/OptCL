"""Audit the pairings and separate acquisition from retained accuracy using integer counts."""
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, median
import sys

here = Path(__file__).resolve().parent
out = here/"results"
sys.path.insert(0, str(here.parent))
from matrix_pair_v377.check import validate, models
from matrix_validation_v365.analyze import write
from matrix_balanced_v375.analyze import desc


def rows(filename):
    with (out/(filename+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    p = validate()
    seeds = p["seeds"]
    raw = {}
    for r in rows("counts"):
        m, s, o, j = r["model"], int(r["seed"]), int(r["order"]), int(r["stage"])
        key = (m,s,o,j,r["domain"])
        if key not in raw:
            raw[key] = {}
        assert r["arm"] not in raw[key]
        raw[key][r["arm"]] = int(r["hits"]), int(r["n"]), int(r["step"])
    assert len(raw)==896
    for key, arms in raw.items():
        assert set(arms)=={"identity","adam","fogo"}
        assert len(set((n,t) for _,n,t in arms.values()))==1
    def difference(m,s,o,j,d):
        r = raw[m,s,o,j,d]
        a,n,_ = r["identity"]
        b = r["fogo"][0]
        return (a-b)*100/n
    def check(x,y):
        assert abs(x-float(y)) < 1e-8,(x,y)
    paired = {(t["model"],int(t["seed"])):t for t in rows("paired")
              if t["control"]=="fogo" and t["group"]=="all"}
    detail, summary, by_domain, old = [], [], [], []
    for m in models:
        for s in seeds:
            for o,seq in enumerate(p["orders"]):
                for j,d in enumerate(seq,1):
                    now = difference(m,s,o,j,d)
                    final = difference(m,s,o,4,d)
                    nxt = difference(m,s,o,min(j+1,4),d)
                    detail.append(dict(model=m,seed=s,order=o,domain=d,position=j,
                                       learned=now,terminal=final,net_retention=final-now,
                                       next_change=nxt-now,subsequent=final-nxt))
            a = [x for x in detail if x["model"]==m and x["seed"]==s]
            assert len(a)==16
            b = [x for x in a if x["position"]<4]
            h = paired[m,s]
            check(mean(x["terminal"] for x in a),h["ap"])
            check(mean(x["terminal"] for x in b),h["old"])
            check(mean(x["learned"] for x in a),h["learn"])
            check(mean(x["net_retention"] for x in b),-float(h["end_loss"]))
            check(float(h["learn"])-.75*float(h["end_loss"]),h["ap"])
            check(.75*float(h["old"])+.25*float(h["last"]),h["ap"])
        for name in ("all",*p["mixed_order"]):
            rs=[x for x in detail if x["model"]==m and (name=="all" or x["domain"]==name)]
            b=[x for x in rs if x["position"]<4]
            def avg(items,key):
                return [mean(x[key] for x in items if x["seed"]==s) for s in seeds]
            if name!="all":
                mixed=[difference(m,s,-1,4,name) for s in seeds]
                by_domain.append(dict(model=m,domain=name,learn=mean(avg(rs,"learned")),
                                      old=mean(avg(b,"terminal")),terminal=mean(avg(rs,"terminal")),
                                      last=mean(avg([x for x in rs if x["position"]==4],"terminal")),
                                      mixed=mean(mixed)))
            for name2 in ("learned","next_change","subsequent","net_retention","terminal"):
                old.append(dict(model=m,domain=name,metric=name2,**desc(avg(b,name2))))
        for s in seeds:
            r=paired[m,s]
            summary.append(dict(model=m,seed=s,delta_ap=float(r["ap"]),initial=float(r["learn"]),
                                retention=-.75*float(r["end_loss"]),old_initial=float(r["old_learn"]),
                                old_retention=-float(r["end_loss"]),old_final=float(r["old"])))
    seeds_out=[]
    for s in seeds:
        by_seed = [x for x in summary if x["seed"]==s]
        v = mean(x["delta_ap"] for x in by_seed)
        cells = [difference(m,s,o,4,d) for m in models for o in range(4) for d in p["mixed_order"]]
        check(mean(cells),v)
        seeds_out.append(v)
    flags=json.loads((out/"decision.json").read_text())
    check(mean(seeds_out),flags["delta"])
    signed=[abs(mean(z*a for z,a in zip(signs,seeds_out))) for signs in product((-1,1),repeat=8)]
    check(sum(q>=abs(mean(seeds_out))-1e-9 for q in signed)/len(signed),flags["p"])
    runs = {(x["model"],int(x["seed"]),int(x["order"]),x["arm"]):x for x in rows("runs")}
    timing, order_pairs = [], []
    for m in models:
        for scope,orders in [("sequential",range(4)),("mixed",[-1])]:
            pairs=[(m,s,o) for s in seeds for o in orders]
            def time(key,arm):
                return float(runs[(*key,arm)]["elapsed"])
            for arm in ("fogo","adam","identity"):
                timing.append(dict(model=m,scope=scope,arm=arm,n=len(pairs),
                                   seconds=median(time(k,arm) for k in pairs),
                                   peak_mib=max(float(runs[(*k,arm)]["peak_mib"]) for k in pairs),
                                   relative_to_fogo=median(time(k,arm)/time(k,"fogo") for k in pairs),
                                   fogo_multiple=median(time(k,"fogo")/time(k,arm) for k in pairs)))
            for k in pairs:
                candidate, other = (runs[(*k,a)] for a in ("identity","fogo"))
                cols=["ap","micro","worst"] if scope=="mixed" else ["ap","old","last","learn","end_loss","worst_old","micro"]
                order_pairs.append(dict(model=m,seed=k[1],order=k[2],candidate_row=candidate["row"],
                                        control_row=other["row"],candidate_ap=float(candidate["ap"]),
                                        control_ap=float(other["ap"]),
                                        **{c:float(candidate[c])-float(other[c]) for c in cols}))
    for n,t in (("stage_pairs",detail),("contributions",summary),("old_stages",old),
                ("domains",by_domain),("time",timing),("trajectory_pairs",order_pairs)):
        write(out/(n+".csv"),t)
    print("verified",len(raw),"matched assessments,",len(seeds_out),"seeds")


if __name__=="__main__":
    main()
