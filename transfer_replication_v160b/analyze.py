"""Run the unchanged paired analysis. Keep the original development run separate."""
from pathlib import Path
import runpy
from statistics import mean
import csv

here=Path(__file__).resolve().parent
original=here.parent/"transfer_competition_v160"


def read(folder,name):
    with (folder/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    assert Path.cwd()==here
    engine=runpy.run_path(str(original/"analyze.py"))
    cfg=engine["cfg"]
    raw=list((here/"references"/"results").glob("pair-*.json"))
    assert len(raw)==24
    for p in raw:
        r=engine["read"](p)
        assert r["steps"]==[540,495] and min(r["book_bytes"])>0
        assert r["rates"]==[[.00005,.00005,.000005]]*2
        assert r["arm"]=="fogo" and r["kind"]!="language" and r["job"]==2*r["i"]
    engine["decision"](engine["summarize"](engine["collect"]()))
    assert set(engine["orders"]).isdisjoint(o for o,s in engine["read"](original/"lock.json")["pairs"])
    primary=cfg["gate"]["primary"]
    tables=[]
    checks=[]
    for stage,folder in (("development",original),("confirmation",here)):
        for r in read(folder,"contrasts"):
            if r["arm"]==primary and r["reference"] not in ("muon",) and r["metric"] in (
                    "old","new","avg","forget","old_blocked","old_within","new_blocked","old_pressure"):
                tables.append(dict(stage=stage,**r))
        all_actions=read(folder,"actions")
        for group in ("vision","cnn","transformer","language","all"):
            for name in cfg["goals"]:
                block=[a for a in all_actions if a["arm"]==name and (group=="all" or group==a["kind"]
                    or (group=="vision" and a["kind"]!="language"))]
                row=dict(stage=stage,group=group,arm=name,n=len(block),moved=sum(int(a["moved"]) for a in block))
                for k in ("old_proxy","old_pressure","new_pressure","old_blocked","new_blocked","a_delta","check",
                              "old","new","avg","relative"):
                    y=[float(a[k]) for a in block]
                    row[k]=mean(y)
                    row[k+"_pos"]=sum(x>0 for x in y)
                    row[k+"_neg"]=sum(x<0 for x in y)
                row["proxy_down_true_up"]=sum(float(a["old_proxy"])<0 and float(a["old_pressure"])>0 for a in block)
                checks.append(row)
    engine["save"]("replication",tables)
    engine["save"]("transfer",checks)


if __name__=="__main__":
    main()
