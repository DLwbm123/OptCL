"""Aggregate development predictions, checking the shared trajectory prefix."""
from pathlib import Path
from statistics import mean
import json

here = Path(__file__).resolve().parent
out = here/"results"
base = here.parent/"pacs_response_v50/results"
read = lambda p:json.loads(p.read_text())
ref = read(base/"decision.json")["summary"]["fogo"]
keys = ("ap","af","old","new","auc")
lines = ["# 两项相对响应代价的校准指标","",
         "|参考|倍率|顺序|AP %|AF pp|域一终点 %|域二终点 %|域二均值 %|",
         "|---|---:|---|---:|---:|---:|---:|---:|"]
decision = {}
selected = None
for arm in ("relative","ray","half"):
    stats = {}
    for m in (1.,.5,2.):
        pair = []
        for i in range(2):
            f = f"cal-316010-{i}-{m}.json"
            old = read(base/f)
            r = read(out/(arm+"-"+f))
            assert r["arm"]==arm and len(r["curve"])==30 and len(r["checks"])==15
            assert old["curve"][:15]==r["curve"][:15]
            joint=read(out/("relative-"+f))
            for c,a in zip(r["checks"],joint["checks"]):
                assert a["gap"]<1.e-7 and a["loss"]<=a["ray_value"]+1.e-6
                assert a["ray_value"]<=.381967
                assert a["degenerate"]==c["degenerate"]
                if not a["degenerate"]:
                    assert abs(a["capacity"]-c["capacity"])<=1.e-6
                    assert abs(a["burden"]-c["burden"])<=1.e-6
                    if arm=="half":
                        assert c["a"]==[.5,.5,.5]
                    elif arm=="ray":
                        assert abs(c["loss"]-a["ray_value"])<1.e-6
            lines.append(f'|{arm}|{m}|'+"→".join(r["order"])+"|"+"|".join(f"{r[k]:.2f}" for k in keys)+"|")
            pair.append(r)
        stats[m] = {k:mean(r[k] for r in pair) for k in keys}
        lines.append(f'|{arm}|{m}|均值|'+"|".join(f"{stats[m][k]:.2f}" for k in keys)+"|")
    choice = min(stats,key=lambda m:(-stats[m]["ap"],stats[m]["af"]))
    assert choice==read(out/(arm+"-selection.json"))["selected"]
    delta = {k:stats[choice][k]-ref[k] for k in keys}
    ok = delta["af"]<0 and min(delta[k] for k in ("ap","new","auc"))>=-1.
    decision[arm] = dict(choice=choice,stats=stats[choice],delta=delta,ok=ok)
    if ok and arm=="relative":
        selected = arm
decision.update(promote=selected)
(out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
(out/"tables.md").write_text("\n".join(lines)+"\n")
print("\n".join(l for l in lines if "|均值|" in l))
print(selected)
