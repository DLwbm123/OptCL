"""The trace arm co-executes two encoders. Only separate training runs measure the costs."""
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import OUT, Images, Sequence, now, record
from response_optimizer.engine import train, numerical_bytes
from response_optimizer.temporal import DualStep
from response_optimizer.step import transfer
from response_optimizer.undo import encode, same
from response_optimizer.tiled import selected_into, restore_into, verify
from cifar100_storage_v110.run import Compressed, backbone, flatten


class Measure:
    def finish(self,*args):
        x,log = super().finish(*args)
        self.last = log
        return x,log

    def activate(self,*args):
        last = self.last
        out = super().activate(*args)
        self.contact = last
        return out

    def settle(self):
        if not hasattr(self,"contact") or not hasattr(self,"accepted"):
            return super().settle()
        begin = now()
        torch.cuda.reset_peak_memory_stats()
        entry = torch.cuda.memory_allocated()
        super().settle()
        self.contact["handoff"] = dict(seconds=now()-begin,entry=entry,peak=torch.cuda.max_memory_allocated())


class Dense(Measure,Compressed):
    mode = "selected"


class Full(Measure,DualStep):
    pass


class Tiles(Measure,DualStep):
    # Keep Measure in the MRO for finish, but supply a different payload for handoff.
    @torch.no_grad()
    def activate(self,s,slow,measure):
        if not hasattr(self,"accepted"):
            assert not s
            return slow
        begin = now()
        model = self.model
        items = backbone(model)
        assert all(a is p for a,(p,_,_) in zip(items,self.anchor)) and len(items)==len(self.anchor)
        assert torch.stack([same(x,b).all() for x,b in zip(items,self.accepted)]).all()
        heads = self.accepted_head
        assert all(same(v[-10:],q).all() for v,q in zip(model.fc.parameters(),heads))
        if self.trace:
            old = flatten(self.accepted)
            want = flatten([q.lerp(p0,(1.-s)*(1.-self.a[j]))
                            for q,(_,p0,j) in zip(self.q,self.anchor)]) if s else old
            full,reference,_ = encode(old,want,"selected")
        # q holds the last proposal and is no longer needed after computing the desired endpoint.
        for q,(_,p0,j),base in zip(self.q,self.anchor,self.accepted):
            if s:
                q.lerp_(p0,(1.-s)*(1.-self.a[j]))
            else:
                q.copy_(base)
        if self.trace:
            assert same(want,flatten(self.q)).all()
        code,info = selected_into(items,self.accepted,self.q,self.tile)
        assert verify(items,code,self.accepted,self.tile)
        assert numerical_bytes(code,model)==info["bytes"]
        if self.trace:
            assert same(full,flatten(items)).all()
            assert len(reference)==len(code)==5
            for a,b in zip(reference,code):
                assert a.dtype==b.dtype and a.shape==b.shape
                assert same(a,b).all() if a.is_floating_point() else torch.equal(a,b)
            info.update(twin=True)
        info.update(encode_seconds=now()-begin,restored=True)
        if s:
            active=measure()
            w,b=transfer(active,self.target)
            model.fc.weight[-10:].copy_(w)
            model.fc.bias[-10:].copy_(b)
        else:
            active=slow
        last,tile=self.last,self.tile
        last["undo"]=info
        self.__dict__.clear()
        self.model,self.tile=model,tile
        self.accepted,self.accepted_head=code,heads
        self.contact=last
        self.versions=[p._version for p in items]
        return active

    @torch.no_grad()
    def settle(self):
        if not hasattr(self,"accepted"):
            return
        begin=now()
        torch.cuda.reset_peak_memory_stats()
        entry=torch.cuda.memory_allocated()
        items=backbone(self.model)
        assert self.versions==[p._version for p in items]
        restore_into(items,self.accepted,self.tile)
        for p,row in zip(self.model.fc.parameters(),self.accepted_head):
            p[-10:].copy_(row)
        self.contact["undo"]["settled"]=True
        self.contact["handoff"]=dict(seconds=now()-begin,entry=entry,peak=torch.cuda.max_memory_allocated())


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((OUT/"lock.json").read_text())
    assert cfg["frozen"] and cfg["tile"]==1024 and cfg["transports"]==["within"]
    training=Images("train")
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_properties(0).name))
    for i,(order,seed) in enumerate(cfg["pairs"]):
        seq=Sequence(training,order)
        assert seq.split=="development" and seq.steps*15==cfg["step_count"]
        def factory(arm,model,panel):
            assert sum(p.numel() for p in backbone(model))==cfg["backbone"]
            ids=seq.fit[model.fc.out_features//10-1]
            kind={"dual":Full,"selected":Dense,"tiled":Tiles,"trace":Tiles}[arm]
            step=kind(model,panel,lambda:seq.train.batches(ids))
            step.tile=cfg["tile"]
            step.trace=arm=="trace"
            return step
        # Balance the order among the three single-encoder runs; the twin check always comes last.
        arms=cfg["arms"][:-1]
        for arm in arms[i:]+arms[:i]+["trace"]:
            path=OUT/f"{seed}-{arm}.json"
            if path.exists():
                item=json.loads(path.read_text())
                assert (item["seed"],item["order"],item["arm"],item["split"])==(seed,order,arm,"development")
                if len(item["stages"])==10:
                    continue
            train(seq,seed,arm,path,factory=factory,transports=cfg["transports"])


if __name__=="__main__":
    main()
