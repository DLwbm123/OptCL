"""Explain the fixed result with domain and period breakdowns. No selection."""
from analyze import out,save,mean,read
import csv


def run():
    assert (out/"decision.json").is_file()
    cells=list(csv.DictReader((out/"cells.csv").open()))
    table,period=[],[]
    for name in ("FOGO","v169","v209"):
        for dom in ("photo","art_painting","cartoon","sketch"):
            group=[a for a in cells if a["role"]==name and a["domain"]==dom]
            before=[float(a["accuracy"]) for a in group if a["stage"]==a["task"]]
            end=[float(a["accuracy"]) for a in group if a["stage"]=="4"]
            assert len(before)==len(end)==6
            table.append(dict(domain=dom,role=name,learn=mean(before),end=mean(end),
                              lost=mean(before)-mean(end)))
        for order in range(3):
            for seed in range(2):
                rows=[a for a in cells if a["role"]==name and int(a["order"])==order and int(a["seed"])==seed]
                v={(int(a["stage"]),int(a["task"])):float(a["accuracy"]) for a in rows}
                assert len(v)==10
                first=mean(v[j,j] for j in range(1,5))
                drop=sum(v[j,j]-v[j+1,j] for j in range(1,4))/4
                later=sum(v[j+1,j]-v[4,j] for j in range(1,4))/4
                end=mean(v[4,j] for j in range(1,5))
                assert abs(first-drop-later-end)<1.e-6
                period.append(dict(role=name,order=order,seed=seed,learn=first,switch=drop,later=later,ap=end))
    save(out,"domains",table)
    save(out,"timing",period)
    for name in ("FOGO","v169","v209"):
        print(name,*[round(mean(a[k] for a in period if a["role"]==name),4) for k in ("learn","switch","later","ap")])


if __name__=="__main__":
    run()
