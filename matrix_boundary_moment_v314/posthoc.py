"""After inspecting the first row, locate differences without altering the frozen test."""
from pathlib import Path
from analyze import read,write,here


def trace(i):
    raw=read(here/"results"/f"run-{i}.json")
    ref=read(here.parent/"matrix_row_dual_v276"/"results"/f"run-{i}.json")
    rows=[]
    for t,(a,b) in enumerate(zip(raw["stages"],ref["stages"],strict=True),1):
        c,k=a["checks"],b["checks"]
        assert c["dual_columns"]==k["dual_columns"]
        observed,base=[dict(zip(r["dual_columns"],r["dual"][0],strict=True)) for r in (c,k)]
        diff=[field for field in base if observed[field]!=base[field]]
        equal=c["totals"]==k["totals"] and c["row_stats"]==k["row_stats"]
        size=[x-y for x,y in zip(a["within"],b["within"],strict=True)]
        row=dict(row=i,stage=t,same_step_totals=int(equal),dual_changes="|".join(diff),
                 within_l1=sum(map(abs,size)),within_net=sum(size),
                 all_correct=sum(a["hits"])-sum(b["hits"]),
                 current_correct=a["hits"][-1]-b["hits"][-1])
        row["old_correct"]=row["all_correct"]-row["current_correct"]
        row["old_sent_current"]=sum(x[-1]-y[-1] for x,y in zip(a["groups"][:-1],b["groups"][:-1],strict=True))
        row["current_sent_old"]=b["groups"][-1][-1]-a["groups"][-1][-1]
        row["current_own_wrong"]=-(row["current_sent_old"]+row["current_correct"])
        rows.append(row)
    return rows


if __name__=="__main__":
    write(here/"results","posthoc",[r for i in range(2) for r in trace(i)])
