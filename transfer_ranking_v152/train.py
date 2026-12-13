"""Replay v151 actions and attribute their effects without fitting to any evaluation label."""
import json
from pathlib import Path
import sys
import runpy
import torch
from ranking import Record, extract, separation, shifts

root = Path(__file__).resolve().parents[1]
previous = root/"transfer_boundary_v151_verify"
if not previous.is_dir():
    previous = root/"transfer_boundary_v151"
sys.path.insert(0,str(previous))
prior = runpy.run_path(str(previous/"train.py"))
from step import source, write, now
from scoring import measuring, batches


@torch.no_grad()
def read(t, ids, dev=False, old=False):
    cols = prior["ref"]["columns"](t)
    with measuring(t):
        parts = [extract(z.float(),y,cols,old) for z,y in batches(t,ids,dev)]
    return Record(*(torch.cat(arr).cpu().numpy() for arr in zip(*parts)))


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    t = source["Task"](i,cfg)
    t.start()
    print("ready",i,flush=True)
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps
    del t.opt
    first,other = t.check[:len(t.check)//2], t.check[len(t.check)//2:]
    states,plan = prior["Endpoint"](t,first).decide()
    risk, offsets = {},{}
    for arm in cfg["readouts"]:
        write(t.matrices,states[arm])
        risk[arm] = read(t,first)
        # Gap differences depend only on maxima, never on labels or eligibility.
        offsets[arm] = float((risk[arm].gap-risk["base"].gap).mean())
    print("locked",i,flush=True)
    frozen = json.loads((previous/"results"/f"pair-{i:02d}.json").read_text())
    assert frozen["initial"]==t.initial
    assert (t.order,t.seed,t.kind)==(frozen["order"],frozen["seed"],frozen["kind"])
    assert "solver_error" in frozen["plan"]["guard3"]
    for arm in cfg["arms"]:
        assert plan["actions"][arm]==frozen["plan"]["actions"][arm]
    valid = t.task.valid if t.text else t.task.seq.valid
    stats,orig = {},None
    for arm,bias in offsets.items():
        write(t.matrices,states[arm])
        obs = dict(risk=risk[arm],check=read(t,other),old=read(t,valid[0],True,True),new=read(t,valid[1],True))
        if orig is None:
            orig = obs
        metrics = separation(obs["old"],obs["new"],orig["old"],orig["new"])
        details = {}
        for panel, current in obs.items():
            d = shifts(current,orig[panel],panel=="old",bias)
            assert all(d[key]==frozen["arms"][arm][panel][key] for key in ("n","correct","lost","won"))
            details[panel] = d
        stats[arm] = dict(bias=bias,parts=details,ranking=metrics)
    write(t.matrices,states["base"])
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",reproduced=True,
                arms=stats,steps=t.steps,seconds=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
