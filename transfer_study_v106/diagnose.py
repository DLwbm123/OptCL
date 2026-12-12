"""Post hoc decomposition of the final write. No model access or selection."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from math import isclose

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from transfer_study_v104.loss_trace import readout
from transfer_study_v104.analyze import table,get


def diagnose(root):
    folder=root/"results"
    lock=get(root/"lock.json")
    for setting in ("vision","language"):
        arms=lock["arms"]+(lock["rank_control"] if setting=="language" else lock["anchors"])
        full=[item for _,seed in lock["pairs"] for a in arms for item in readout(folder,setting,seed,a)]
        table(folder/(setting+"_trace.csv"),full)
        for arm in ["base","balanced","equal","isotropic"]:
            print(setting,arm)
            for t in ("acquisition","one_later","final"):
                rows=[v for v in full if v["arm"]==arm and v["when"]==t]
                print(t,*(f"{mean(r[k] for r in rows):.2f}" for k in ("seen","within","cross")))
        output=[]
        for order,seed in lock["pairs"]:
            trial=get(folder/f"{setting}-{seed}-balanced.json")
            assert trial["split"]=="development" and len(trial["stages"])==10
            for stage,d in enumerate(trial["stages"][1:],2):
                row=dict(order=order,seed=seed,stage=stage)
                for phase,groups in d["audit"].items():
                    assert len(groups)==stage
                    row[phase+"_ap"]=mean(v["seen"] for v in groups)
                    for k in ("seen","within","cross"):
                        row[phase+"_new_"+k]=groups[-1][k]
                        row[phase+"_old_"+k]=mean(v[k] for v in groups[:-1])
                for k in list(row):
                    if k.startswith("accepted_"):
                        item=k[len("accepted_"):]
                        row["delta_"+item]=row[k]-row["proposal_"+item]
                assert isclose(row["delta_ap"],(row["delta_new_seen"]+
                               (stage-1)*row["delta_old_seen"])/stage,abs_tol=1e-9)
                output.append(row)
        table(folder/(setting+"_shift.csv"),output)
        for label,items in (("all",output),("last",[x for x in output if x["stage"]==10])):
            print(setting,label,len(items),"AP+,old+,new+",
                  [sum(x["delta_"+k]>0 for x in items) for k in ("ap","old_seen","new_seen")])
            for p in ("proposal","accepted","delta"):
                print(p,*(round(mean(x[p+"_"+k] for x in items),3) for k in
                     ("ap","old_seen","new_seen","new_within","new_cross")))


if __name__=="__main__":
    diagnose(HERE)
