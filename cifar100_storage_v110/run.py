"""One live model, an undo record, and the original dual trajectory on the training split."""
from pathlib import Path
import sys
import json
import torch
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import OUT,Images,Sequence,record,now
from response_optimizer.engine import train,numerical_bytes
from response_optimizer.portfolio import build
from response_optimizer.step import transfer
from response_optimizer.temporal import DualStep
from response_optimizer.undo import encode,restore,same,WIDTH


def backbone(model):
    return [p for k,p in model.named_parameters() if not k.startswith("fc.")]


def flatten(items):
    return torch.cat([p.view(-1) for p in items])


def copy(items,flat):
    torch._foreach_copy_(items,[v.view_as(p) for v,p in zip(flat.split([p.numel() for p in items]),items)])


class Compressed(DualStep):
    def finish(self,*args):
        slow,log=super().finish(*args)
        self.log=log
        return slow,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        if not hasattr(self,"accepted"):
            assert not s
            return slow
        model=self.model
        items=backbone(model)
        assert all(a is p for a,(p,_,_) in zip(items,self.anchor)) and len(items)==len(self.anchor)
        begin=now()
        base=flatten(self.accepted)
        assert same(base,flatten(items)).all()
        assert all(same(p[-10:],saved).all() for p,saved in zip(model.fc.parameters(),self.accepted_head))
        if s:
            desired=flatten([q.lerp(p0,(1.-s)*(1.-self.a[j]))
                             for q,(_,p0,j) in zip(self.q,self.anchor)])
        else:
            desired=base
        value,code,log=encode(base,desired,self.mode)
        copy(items,value)
        # Validate the actual written model before releasing all encoder scratch tensors.
        assert same(restore(flatten(items),code),base).all()
        assert numerical_bytes(code,model)==log["bytes"]
        log["encode_seconds"]=now()-begin
        if s:
            active=measure()
            w,b=transfer(active,self.target)
            model.fc.weight[-10:].copy_(w)
            model.fc.bias[-10:].copy_(b)
        else:
            active=slow
        # Only the packed inverse and the ten long-term classifier rows survive deployment.
        last=self.log
        last["undo"]=log
        heads=self.accepted_head
        self.__dict__.clear()
        self.model=model
        self.accepted=code
        self.accepted_head=heads
        self.receipt=log
        self.versions=[p._version for p in items]
        return active

    @torch.no_grad()
    def settle(self):
        if not hasattr(self,"accepted"):
            return
        begin=now()
        items=backbone(self.model)
        assert self.versions==[p._version for p in items]
        copy(items,restore(flatten(items),self.accepted))
        for p,row in zip(self.model.fc.parameters(),self.accepted_head):
            p[-10:].copy_(row)
        self.receipt["restore_seconds"]=now()-begin
        self.receipt["settled"]=True


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((OUT/"lock.json").read_text())
    assert cfg["frozen"] and cfg["block_size"]==WIDTH and cfg["transports"]==["within"]
    training=Images("train")
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_properties(0).name))
    for i,(order,seed) in enumerate(cfg["pairs"]):
        seq=Sequence(training,order)
        assert seq.split=="development" and seq.steps*15==cfg["step_count"]
        def factory(arm,model,panel):
            if arm not in ("selected","single","uniform"):
                return build(seq,arm,model,panel)
            assert sum(p.numel() for p in backbone(model))==cfg["backbone"]
            ids=seq.fit[model.fc.out_features//10-1]
            step=Compressed(model,panel,lambda: seq.train.batches(ids))
            step.mode=arm
            return step
        arms=cfg["arms"]
        j=i%len(arms)
        for arm in arms[j:]+arms[:j]:
            path=OUT/f"{seed}-{arm}.json"
            if path.exists():
                entry=json.loads(path.read_text())
                assert (entry["seed"],entry["order"],entry["arm"],entry["split"])==(seed,order,arm,"development")
                if len(entry["stages"])==10:
                    continue
            train(seq,seed,arm,path,factory=factory,transports=cfg["transports"])


if __name__=="__main__":
    main()
