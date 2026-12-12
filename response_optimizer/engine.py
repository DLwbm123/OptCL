"""Shared ten-task training loop. Evaluation has no return path into updates."""
import json
from copy import deepcopy
from pathlib import Path
import torch
from .cifar import OUT, Images, Sequence, initialize, expand, capture, strict, epoch, now, metrics, score, record
from .blocks import BlockStep
from .step import ResponseStep
from .readout import JointReadout
from .evaluation import final_audit
from .temporal import DualStep

MEAN_BLOCKS = (0.08730294862339552, 0.3044898514940063, 0.32184393525462435)
MEAN_SCALAR = 0.3694532383472072


def numerical_bytes(obj, model):
    """Unique numerical storage, excluding model parameters and buffers."""
    seen = {id(model)}
    storage = {(t.device, t.untyped_storage().data_ptr())
               for t in (*model.parameters(), *model.buffers())}

    def visit(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            s = x.untyped_storage()
            key = (x.device, s.data_ptr())
            if key in storage:
                return 0
            storage.add(key)
            return s.nbytes()
        if isinstance(x, dict):
            return sum(visit(v) for v in x.values())
        if isinstance(x, (tuple, list)):
            return sum(visit(v) for v in x)
        if isinstance(x, (torch.optim.Optimizer, torch.nn.Module, ResponseStep, BlockStep)) or \
                type(x).__module__ == "response_optimizer.frame" or \
                type(x).__module__.startswith("interventions"):
            return visit(vars(x))
        return 0

    return visit(obj)


def controller(arm, model, panel):
    if arm in ("adam", "frozen", "fogo", "muon"):
        return None
    if arm in ("block", "vector", "noold", "lifted"):
        return BlockStep(model, panel, MEAN_BLOCKS if arm=="vector" else None, risk=arm!="noold")
    if arm in ("scalar", "constant", "local", "isotropic", "scaled"):
        return ResponseStep(model, panel()[0], 10, risk=arm if arm in ("local", "isotropic") else "none",
                            fixed=MEAN_SCALAR if arm=="constant" else None)
    raise ValueError(arm)


def train(seq, seed, arm, path, reference=None, factory=controller, transports=()):
    model = initialize(seed)
    paired = arm in ("coherent","target","paired")
    if paired:
        from .orbit import Mirror
        aux = Mirror(seq.train)
    readout = JointReadout(512, 100, "cuda")
    history = {key:JointReadout(512,100,"cuda") for key in transports if key!="split"}
    if transports:
        from .frame import carry
    if "split" in transports:
        assert "whole" in history
    books = None
    matrices, stages = {}, []
    for g, ids in enumerate(seq.fit):
        torch.cuda.reset_peak_memory_stats()
        start = now()
        expand(model, g*10, seed)
        old = {k: p[:10*g].clone() for k, p in model.fc.state_dict().items()}

        def panel():
            original = capture(model, seq.train, ids)
            if not paired:
                return original
            mirrored = capture(model, aux, ids)
            return tuple(torch.cat([u,v]) for u,v in zip(original,mirrored))

        ctl = factory(arm, model, panel)
        temporal = isinstance(ctl,DualStep) and getattr(ctl,"expose",True)
        entry_seconds = 0.
        if transports:
            if isinstance(ctl,BlockStep) and ctl.fixed is None:
                entry = ctl.x.float()
            else:
                begin_read = now()
                entry = panel()[0]
                entry_seconds = now()-begin_read
        ref = arm in ("fogo", "muon", "lifted")
        opt = None
        if ref:
            opt = reference(model, g, "fogo" if arm=="lifted" else arm, books)
            books = None
        elif arm!="frozen":
            opt = torch.optim.Adam(model.parameters(), lr=2.5e-5)
        checks = []
        xtrain = None
        stride = 3 if arm=="scaled" else 1
        if opt is not None:
            for ep in range(15):
                epoch(model, opt, seq, g, seed, ep)
                if ctl is not None and (ep+1)%stride==0:
                    x, z = panel()
                    isblock = isinstance(ctl, BlockStep)
                    extra = ctl.proposal(x) if isblock and ctl.fixed is None else None
                    with strict():
                        xtrain, log = ctl.commit(x, z, lambda: panel()[0], extra if isblock else stride)
                    checks.append(log)
                    del x, z, extra
        if ref:
            books = opt.end(expected_steps=15*seq.steps)
        assert all(torch.equal(p[:g*10], old[k]) for k,p in model.fc.state_dict().items())
        if temporal:
            with strict():
                active = ctl.activate(checks[-1]["s"],xtrain,lambda:panel()[0])
            assert all(torch.equal(p[:g*10],old[k]) for k,p in model.fc.state_dict().items())
        backbone_seconds = now()-start-entry_seconds
        state = numerical_bytes([opt.opt if ref else opt, books, ctl], model)
        persistent = numerical_bytes(books, model)
        standby = (numerical_bytes([ctl.accepted,ctl.accepted_head],model)
                   if temporal and hasattr(ctl,"accepted") else 0)
        del opt
        if not temporal:
            del ctl
        t0 = now()
        if xtrain is None:
            xtrain = panel()[0]
        if paired:
            assert temporal and len(active)==len(xtrain)==2*len(ids)
            xtrain = xtrain[:len(ids)]
            active = active[:len(ids)]
            if transports:
                entry = entry[:len(ids)]
        labels = seq.lut[seq.train.y[ids]]
        width = 10*(g+1)
        current = {}
        if temporal:
            branch = deepcopy(readout)
            branch.observe(active,labels,width)
            current["unit"] = branch
        else:
            current["unit"] = readout
        readout.observe(xtrain,labels,width)
        if transports:
            with strict():
                for key,base in history.items():
                    assert key in ("whole","within")
                    center = key=="within"
                    slow = carry(base,entry,xtrain,labels,center)[0] if g else deepcopy(base)
                    if temporal:
                        live = carry(base,entry,active,labels,center)[0] if g else deepcopy(base)
                        live.observe(active,labels,width)
                        current[key] = live
                    else:
                        current[key] = slow
                    if key=="whole" and "split" in transports:
                        if temporal:
                            split = carry(slow,xtrain,active,labels,True)[0] if g else deepcopy(slow)
                            split.observe(active,labels,width)
                            current["split"] = split
                        else:
                            current["split"] = slow
                    slow.observe(xtrain,labels,width)
                    history[key] = slow
                del entry
        read_seconds = now()-t0+entry_seconds
        del xtrain
        if temporal:
            del active
        peak = torch.cuda.max_memory_allocated()
        t0 = now()
        features, raw, y = seq.evaluate(model, g)
        outputs = {k:h(features) for k,h in current.items()}
        if arm!="frozen":
            outputs["raw"] = raw
        audit = {}
        for name, z in outputs.items():
            matrices.setdefault(name, []).append(score(z, y))
            if seq.split=="official" and g==9:
                audit[name] = final_audit(z,y,seq.classes)
        del outputs, z, features, raw, y
        if temporal:
            ctl.settle()
            del ctl
        eval_seconds = now()-t0
        stages.append(dict(train=backbone_seconds+read_seconds, update=backbone_seconds, readout=read_seconds,
                           evaluate=eval_seconds, state=state, retained=persistent,
                           readout_bytes=numerical_bytes(readout, model), peak=peak, checks=checks))
        if transports:
            stages[-1].update(readout_all=numerical_bytes([history,readout,current],model),
                              standby=standby,readout_entry=entry_seconds,
                              readout_one=numerical_bytes([readout,current["unit"]],model))
        del current
        endpoints = {h:metrics(m) for h,m in matrices.items()}
        record(path.name, dict(arm=arm, seed=seed, order=seq.order, classes=seq.classes.tolist(),
                               split=seq.split, train_per_task=len(ids), eval_per_task=len(seq.valid[g]),
                               steps=seq.steps*15 if arm!="frozen" else 0,
                               matrices=matrices, stages=stages, endpoints=endpoints, audit=audit))
        print("progress", seed, arm, g+1, round(stages[-1]["train"],2), flush=True)


def run(pairs, arms, official=False, reference=None, factory=controller):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = Images("train")
    test = Images("test") if official else None
    for i, (order, seed) in enumerate(pairs):
        seq = Sequence(data, order, test)
        for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
            path = OUT/f"{seed}-{arm}.json"
            if path.exists():
                state = json.loads(path.read_text())
                assert (state["order"], state["seed"], state["arm"], state["split"])==(
                    order, seed, arm, seq.split)
                if len(state["stages"])==10:
                    continue
            train(seq, seed, arm, path, reference, factory)
