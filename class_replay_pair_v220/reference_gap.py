"""Read previously published final scores only. No fitting or training imports."""
from pathlib import Path
from statistics import mean,stdev
from paired import load,accuracy,write

here = Path(__file__).resolve().parent
old = here.parent/"visual_benchmark_v170"/"results"
# arXiv 2606.10406v2, Appendix G Table 10 and Appendix F Table 6.
settings = [(10,[2,52,54,56,58],46.35,48.27),(100,[66,68,70,72,74],20.94,66.06)]


def audit():
    rows,sums = [],[]
    for c,indices,paper,af in settings:
        group = []
        for i,idx in enumerate(indices,1):
            run = load(old/f"run-{idx}.json")
            assert run["job"]==[1 if c==10 else 3,3,0,i,0]
            r = dict(classes=c,source=idx,seed=i,**accuracy(run))
            assert len(run["stages"])==(5 if c==10 else 10)
            group.append(r)
        rows.extend(group)
        n = 5 if c==10 else 10
        point = {k:mean(r[k] for r in group) for k in accuracy(run)}
        required_old = (n*paper-100)/(n-1)
        gap = paper-point["AP"]
        assert abs(point["AP"]-((n-1)*point["old"]+point["last"])/n)<1e-6
        floor = (n-1)/n*(required_old-point["old"])
        assert abs(floor-(gap-(100-point["last"])/n))<1e-6
        sums.append(dict(classes=c,**point,AP_sd=stdev(r["AP"] for r in group),
                         AF_sd=stdev(r["AF"] for r in group),
                         paper_AP=paper,paper_AF=af,AP_gap=gap,
                         old_needed_at_perfect_last=required_old,delta_old_needed=required_old-point["old"],
                         AP_gap_from_old_at_least=floor, share_percent=100*floor/gap,
                         conditional_paper_peak=paper+af))
    dst = here/"results"
    dst.mkdir(exist_ok=True)
    write(dst,"history",rows)
    write(dst,"history-gap",sums)
    for r in sums:
        print({k:round(v,4) for k,v in r.items()})


if __name__=="__main__":
    audit()
