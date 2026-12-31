"""Check time alignment, identity at zero and exact resumption on one GPU."""
import json,sys,copy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_concurrence_v368.observer import Observer
from matrix_probe_v364.optimizer import WindowStep
from matrix_pulse_v369.optimizer import PulseStep

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18049)


def params(src):
    return [torch.nn.Parameter(v.detach().clone()) for v in src]


def diff(a,b):
    return torch.stack([(x-y).abs().max() for x,y in zip(a,b,strict=True)]).max().item()


@torch.no_grad()
def check():
    init=[torch.randn(*s,device="cuda") for s in [(12,64),(12,64),(44,12),(7,64),(1,128),(12,)]]
    groups=[params(init) for _ in range(6)]
    opts=[Observer(groups[0]),WindowStep(groups[1]),
          PulseStep(groups[2],mode="flat",constant=0.),
          PulseStep(groups[3],mode="flat",constant=1.),
          PulseStep(groups[4],diagnostics=True),
          PulseStep(groups[5],mode="late",diagnostics=True)]
    direction=[torch.randn_like(v) for v in init]
    for tick in range(1,111):
        gs=[torch.randn_like(v) for v in init]
        if 51<=tick<=65 or 86<=tick<=95:
            gs=[u*(20. if i%2 else .02)+.001*w for i,(w,u) in enumerate(zip(gs,direction))]
        for ps,opt in zip(groups,opts,strict=True):
            for p,g in zip(ps,gs,strict=True):
                p.grad=g
            opt.step()
        if tick==57:
            for j in (4,5):
                ps=params(groups[j])
                opt=PulseStep(ps,diagnostics=True)
                opt.load_state_dict(copy.deepcopy(opts[j].state_dict()))
                groups.append(ps)
                opts.append(opt)
        if tick==44:
            assert diff(groups[4],groups[2])==0
    assert diff(groups[0],groups[2])==diff(groups[1],groups[3])==0
    assert diff(groups[4],groups[6])==diff(groups[5],groups[7])==0
    signal=opts[0].report()["0"]
    errs=[]
    for j in (4,5):
        log=opts[j].report()
        assert len(log["used"])==14
        assert log["score"]==signal[4:]
        weights=[]
        v=0.
        for b,z in enumerate(signal,5):
            v=max(.75*v,max(0.,1.-2./max(z,1e-12)))
            if b>=9:
                weights.append(v)
        if j==5:
            weights=([0.]*4+weights)[:len(weights)]
        errs.extend(abs(w-u)for w,u in zip(weights,log["used"],strict=True))
    assert max(errs)<1.e-5 and diff(groups[0],groups[4])>0
    return dict(error=max(errs),steps=110,zero=0.,one=0.,resume=0.,active=diff(groups[0],groups[4]))


result=check()
print(result,flush=True)
(here/"results/math.json").write_text(json.dumps(result)+"\n")
