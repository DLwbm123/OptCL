"""Recover both endpoints with the frozen v134 trainer. Do not run v134 perturbations."""
import sys, os, json, gc, shutil
from pathlib import Path
import torch
import transformers

root = Path.cwd().parent
prev = root / "transfer_spectrum_v134"
sys.path[:0] = [str(root), str(prev)]
from transfer_spectrum_v134 import run as prior
from response_optimizer.cifar import record, now


def read(p):
    return json.loads(Path(p).read_text())


def check_space():
    used = sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())
    assert used < 4_000_000_000 and shutil.disk_usage(".").free > 5_000_000_000


def setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)


def reference(i):
    return read(prev/"results"/f"pair-{i:02d}.json")


def replay(i, factory):
    expected = reference(i)
    cfg = read(prev/"lock.json")
    path = Path("private") / f"{i:02d}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["i"] == i and saved["verified"]
        return
    old_eval, old_end = prior.evaluate, prior.interventions
    snapshots = {}
    def capture(task,g,text):
        scores = old_eval(task,g,text)
        if g == 0 or scores == expected["frames"][-1]["scores"]:
            snapshots[g] = {n:p.detach().cpu().clone()
                            for n,p in task.model.named_parameters() if p.requires_grad}
        return scores
    try:
        prior.evaluate = capture
        prior.interventions = lambda *args: {}
        result = prior.train_pair(cfg, expected["setting"], expected["arm"], expected["seed"],
                                  expected["order"], i, factory)
    finally:
        prior.evaluate, prior.interventions = old_eval, old_end
    for key in ("initial","shape","steps","rates","books","norms"):
        assert result[key] == expected[key], (i,key)
    assert result["frames"][-1]["scores"] == expected["frames"][-1]["scores"], i
    assert len(snapshots) == 2
    check_space()
    tmp = path.with_suffix(".tmp")
    torch.save(dict(i=i, states=snapshots, verified=True), tmp)
    tmp.replace(path)
    record("train-%02d.json"%i,dict(i=i,checks=True,seconds=result["seconds"]))
    print("stage",i,2,round(result["seconds"],2),flush=True)


if __name__=="__main__":
    setup()
    cfg = read("lock.json")
    assert cfg["frozen"] and cfg["split"]=="development"
    lane = int(os.environ["LANE"])
    factory = prior.load(deterministic=True)
    if lane==0:
        record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_properties(0).name,transformers=transformers.__version__))
    for i in cfg["lanes"][lane]:
        replay(i,factory)
        gc.collect()
        torch.cuda.empty_cache()
