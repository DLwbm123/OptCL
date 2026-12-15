"""Same tasks at entry, after one more task, and at the end. No image access."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
from analyze import load, out, table


def measure(record, members):
    """All counts are for disjoint fixed-size groups of 500 examples."""
    s = record["stages"]
    points = {}
    for tag, step in [("entry", lambda j:j), ("next",lambda j:j+1), ("end",lambda j:9)]:
        def avg(f):
            return mean(f(s[step(j)],j)/5 for j in members)
        points[tag] = avg(lambda r,j:r["seen"][j])
        points[tag+"_local"] = avg(lambda r,j:r["within"][j])
        points[tag+"_gap"] = points[tag+"_local"] - points[tag]
    for key, a, b in [("near","entry","next"),("far","next","end"),("all","entry","end")]:
        points[key+"_loss"] = points[a]-points[b]
        points[key+"_local"] = points[a+"_local"]-points[b+"_local"]
        points[key+"_cross"] = points[b+"_gap"]-points[a+"_gap"]
        assert abs(points[key+"_local"]+points[key+"_cross"]-points[key+"_loss"])<1e-8
    # Conditional on wrong group, only the margins of this two-way table were saved.
    # Bound the intersection of 'local correct' and 'classified in the last task'.
    bounds = []
    for j in members:
        h = s[9]["within"][j]-s[9]["seen"][j]
        b = s[9]["groups"][j][-1]
        e = 500-s[9]["groups"][j][j]
        assert 0<=h<=e and 0<=b<=e
        bounds.append((e,b,max(0,h+b-e),min(h,b)))
    for k,vals in zip(("wrong_group","latest","latest_loss_min","latest_loss_max"),zip(*bounds)):
        points[k] = mean(vals)/5
    assert points["latest_loss_min"]<=points["latest_loss_max"]<=points["end_gap"]+1e-8
    return points


def build(n):
    raw = []
    group = defaultdict(list)
    for (m,p,a),r in load(n).items():
        for label,idx in [("1-5",range(5)),("6-9",range(5,9)),("1-9",range(9))]:
            v = measure(r,idx)
            raw.append(dict(model=r["model"],arm=a,pair=p,order=r["order"],seed=r["seed"],tasks=label,**v))
            group[r["model"],a,label].append(v)
    rows = [dict(model=m,arm=a,tasks=l,n=len(u),**{k:mean(b[k] for b in u) for k in u[0]})
            for (m,a,l),u in sorted(group.items())]
    table(out/f"cohort-{n}.csv",raw)
    table(out/f"cohort-means-{n}.csv",rows)
    return rows


if __name__=="__main__":
    for p in sorted(Path(".").glob("phase[0-9]*.json")):
        build(int(p.stem[5:]))
