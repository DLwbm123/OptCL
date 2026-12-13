"""Secondary sign and leave-one-order-out diagnostics. No candidate selection."""
import csv
from statistics import mean
from analyze import out,save,cfg,primary,eps


def read_csv(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def diagnostic():
    pairs=read_csv("paired")
    steps={(int(r["i"]),r["arm"]):r for r in read_csv("solver")}
    index={(int(r["i"]),r["arm"]):r for r in pairs}
    per=[]
    for i in range(1,19):
        for a in ("maximin","residual","pool","length","permuted","worst","no_memory",primary):
            s=steps[i,a]
            row=index[i,a]
            ok=s["accepted"]=="True"
            q={k:row[k] for k in ("cohort","i","order","seed","kind","arm")}
            q.update(changed_pool=int(s["changed_pool"])>0,
                     norm=float(s["actual_norm"]),debit=float(s["debit"]),
                     source_linear=(float(s["pooled"]) if ok else 0.),
                     adjusted_linear=(float(s["pooled"])-float(s["debit"]) if ok else 0.))
            for key in ("risk","check","new"):
                q[key+"_gain"]=float(row[key+"_loss_gain"])
                q[key+"_accuracy"]=float(row["delta_"+key+"_cross"])
            for key in ("check","new"):
                lin=float(row[key+"_raw"])
                q[key+"_linear"]=lin
                q[key+"_linear_flip"]=q["source_linear"]>eps and lin< -eps
                q[key+"_adjusted_flip"]=q["adjusted_linear"]>eps and lin< -eps
                q[key+"_nonlinear_flip"]=lin>eps and q[key+"_gain"]< -eps
                q[key+"_threshold_flip"]=q[key+"_gain"]>eps and q[key+"_accuracy"]< -eps
                q[key+"_accuracy_flip"]=q["risk_accuracy"]>=-eps and q[key+"_accuracy"]< -eps
            per.append(q)
    save("signs",per)
    jack=[]
    fields=("check_linear","new_linear","check_loss_gain","new_loss_gain","new_cross",
            "old_cross","old","new","avg")
    for ref in ("pool","residual","maximin","length","permuted","worst","no_memory","fixed"):
        for left_out,_ in cfg["pairs"]:
            use=[i for i in range(1,19) if int(index[i,ref]["order"])!=left_out]
            assert len(use)==15
            delta={k:mean(float(index[i,primary][k])-float(index[i,ref][k]) for i in use)
                     for k in fields}
            jack.append(dict(reference=ref,omitted=left_out,**delta))
    save("leave_order_out",jack)


if __name__=="__main__":
    diagnostic()
