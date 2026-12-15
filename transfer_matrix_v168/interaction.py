"""Exploratory two-factor decomposition on the original two development streams only."""
from statistics import mean
from analyze import table,out
from contrast import paired


def decompose():
    # Baseline 2 has neither reallocation, 18 pools, 19 keeps new coefficients at 1.
    data={a:paired(4,a,0,2) for a in [16,18,19]}
    keys=("acc","af","old","early","within","old_early_local","first","aaa",
          "plastic","last","first_cross","first_local","later_cross","later_local","to_last")
    rows=[]
    for i in range(2):
        assert len({(s[i]["order"],s[i]["seed"]) for s in data.values()})==1
        a,b,c=[data[k][i] for k in [16,18,19]]
        for key in keys:
            combined,between,inside=a[key],b[key],c[key]
            cross=(combined-inside)-between
            rows.append(dict(order=a["order"],seed=a["seed"],measure=key,between=between,
                inside=inside,interaction=cross,combined=combined,inside_when_between=combined-between,
                between_when_inside=combined-inside))
    table(out/"interaction-4.csv",rows)
    keys_to_avg=list(rows[0])[3:]
    averages=[dict(measure=k,**{m:mean(r[m] for r in rows if r["measure"]==k) for m in keys_to_avg})
              for k in keys]
    table(out/"interaction-means-4.csv",averages)
    return averages


if __name__=="__main__":
    decompose()
