"""Independent confirmation. Import the audited implementations without rewriting the solver."""
import copy
import gc
from pathlib import Path
import importlib.util
import sys
import torch

here=Path(__file__).resolve().parent
prior=here.parent/"transfer_matrix_v164"
sys.path.insert(0,str(prior))
spec=importlib.util.spec_from_file_location("paired",prior/"train.py")
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
base=study.base
cfg=base.cfg


def run(order,seed,inputs):
    seq=base.Sequence(inputs,order)
    seq.fit[1]=base.ids2(seq)
    print("pair",order,seed,flush=True)
    net=base.initialize(seed)
    base.expand(net,0,seed)
    base.poly=study.low
    opt=base.Step(net,0,"native",seed)
    first=base.run_phase(net,seq,0,opt,seed,"native",inputs)
    opt.zero_grad()
    net.eval()
    before=base.now()
    basis=[]
    for _,acc in opt.sketch:
        q,r=torch.linalg.qr(acc)
        d=r.diagonal(dim1=-2,dim2=-1).abs()
        assert (d.min(-1).values>1e-7*d.max(-1).values).all()
        basis.append((q,None,None,None,None))
    del opt
    # Only the basis is needed by the second moment calculation.
    # Provide compatible unused placeholders for the two legacy branches.
    inputs_for_probes=[]
    for (q,*_),ps in zip(basis,base.group_weights(net)):
        b,m,r=q.shape
        n=study.flat(ps[0]).shape[1]
        inputs_for_probes.append((q,None,q.new_zeros((b,r,n)),None,None))
    sources,mstat=study.moments(net,seq,inputs_for_probes,seed)
    memory=sources["turn"]
    del sources,basis,inputs_for_probes
    mstat["total_seconds"]=base.now()-before
    mstat["bytes"]=sum(x.numel()*x.element_size() for group in memory for x in group)
    base.expand(net,10,seed)
    start=copy.deepcopy(net.state_dict())
    results={}
    for name in cfg["arms"]:
        base.poly=study.low if name=="plain" else study.high
        net.load_state_dict(start)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(seed+1)
        if name in ("joint","reverse"):
            opt=study.Profile(net,1,"turn" if name=="joint" else name,seed,memory,graph=True)
        else:
            opt=study.Plain(net,1,"plain",seed,graph=True)
        v=base.run_phase(net,seq,1,opt,seed,"branch_"+name,inputs)
        if name in ("joint","reverse"):
            v["diagnostics"],_=opt.diagnostics()
            v["audit"]=opt.audit()
        results[name]=v
        del opt
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                first=first,moment=mstat,arms=results)


if __name__=="__main__":
    assert cfg["frozen"] and cfg["primary"]=="joint" and cfg["reference"]=="fine"
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    study.low=study.Polynomial("cuda",torch.float32)
    study.high=study.Higher("cuda",torch.float32)
    inputs=base.Images("train")
    for pair in cfg["pairs"]:
        name=f"pair-{pair[0]}.json"
        if not (Path("results")/name).exists():
            base.write(name,run(*pair,inputs))
            gc.collect()
            print("complete",pair[0],flush=True)
    print("done",flush=True)
