"""Directional diagnostics after all decisions are sealed. No model access."""
import csv
from statistics import mean
from analyze import out,save,cfg,primary,eps,arms,reference


def read_csv(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def diagnostic():
    idx={(int(r["i"]),r["arm"]):r for r in read_csv("paired")}
    step={(int(r["i"]),r["arm"]):r for r in read_csv("solver")}
    assert len(idx)==18*len(arms)
    labels=("i","kind","cohort","order","seed")
    fields=("old_linear","old_ce_gain","old_remainder","old","old_cross","old_within",
            "new","new_within","new_cross","new_vs_old","avg","risk_cross","risk_loss_gain",
            "new_raw","new_loss_gain","check_raw","check_loss_gain","check_cross",
            "teacher_gain","T","M","N","I","R","robust_objective","release","restore")
    paired,leave=[],[]
    for compare in arms:
        if compare==primary:
            continue
        group=[]
        for i in range(1,19):
            main,other=idx[i,primary],idx[i,compare]
            diffs={k:float(main[k])-float(other[k]) for k in fields}
            p=step[i,primary]
            obs={k:main[k] for k in labels}
            obs.update(against=compare,**diffs)
            obs.update(teacher_retention=float(p["retention"]) if p["retention"] else None,
                old_gradient_loss=diffs["old_linear"]< -eps,
                old_linear_to_ce=diffs["old_linear"]>eps and diffs["old_ce_gain"]< -eps,
                old_ce_to_acc=diffs["old_ce_gain"]>eps and diffs["old"]< -eps,
                new_linear_to_loss=diffs["new_raw"]>eps and diffs["new_loss_gain"]< -eps,
                new_loss_to_acc=diffs["new_loss_gain"]>eps and diffs["new_cross"]< -eps,
                old_and_new_cross=diffs["old"]>=-eps and diffs["new_cross"]>eps)
            group.append(obs)
            if compare==reference:
                assert diffs["teacher_gain"]>=0.
                assert abs(diffs["T"]-diffs["restore"]+diffs["release"])<eps
        for omitted,_ in cfg["pairs"]:
            use=[r for r in group if int(r["order"])!=omitted]
            assert len(use)==15
            leave.append(dict(against=compare,omitted=omitted,**{k:mean(r[k] for r in use) for k in fields}))
        paired.extend(group)
    save("diagnostics",paired)
    save("leave_order_out",leave)


if __name__=="__main__":
    diagnostic()
