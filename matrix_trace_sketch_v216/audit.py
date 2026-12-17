"""Report the prespecified stop without ranking any of the four trajectories."""
from pathlib import Path
from analyze import read,save,verify
import json

out=Path(__file__).resolve().parent/"results"


def audit():
    plan=read(out.parent/"plan.json")
    logs,fail=[],[]
    for i in range(4):
        r=read(out/f"run-{i}.json")
        assert r["rule"]==plan["rules"][i] and r["job"]==plan["jobs"][i] and len(r["stages"])==10
        for t,s in enumerate(r["stages"],1):
            assert s["stage"]==t and s["selected_step"]==s["history_step"]<=s["steps"]
            fields=("steps","selected_step","history_step","max_excess","actual_excess","rounding_units",
                    "trace_error","entry_bytes","optimizer_history")
            logs.append(dict(row=i,rule=r["rule"],seed=r["job"][3],stage=t,**{k:s[k] for k in fields}))
            if s["actual_excess"]>=.01:
                fail.append([i,t])
            else:
                verify(s)
    assert fail==[[i,t] for i in (0,1) for t in range(2,11)]
    result=dict(selection=None,passed=False,scored=False,reason="actual_excess",
                threshold=.01,affected=fail,total_steps=sum(z["steps"] for z in logs),
                worst=max(z["actual_excess"] for z in logs))
    save(out,"numerics",logs)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["total_steps"],result["worst"],max(z["rounding_units"] for z in logs),
          max(z["trace_error"] for z in logs),max(z["max_excess"] for z in logs))


if __name__=="__main__":
    audit()
