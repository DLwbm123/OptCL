"""Read only an evaluation copy. Keep no per-example data in the output."""
import copy
import torch


def counts(output,y,task):
    hit=output.argmax(-1)==y
    within=output[...,2*task:2*task+2].argmax(-1)==y%2
    cross=within & ~hit
    return hit,within,cross


class Terminal:
    @torch.no_grad()
    def __init__(self,model,task,phase):
        self.net=copy.deepcopy(model).eval().requires_grad_(False)
        self.total={k:torch.zeros_like(p) for k,p in model.named_parameters() if p.ndim>1}
        assert len(self.total)==22
        self.data=[]
        self.steps=[]
        for j,sub in enumerate(task._task_test_datasets[:phase+1]):
            ids=torch.as_tensor(sub.indices,dtype=torch.long)
            y=torch.tensor(sub.dataset.targets,dtype=torch.long)[ids].cuda()
            x=sub.dataset.fixed[ids].cuda()
            assert len(y)==1000 and (y//2==j).all()
            self.data.append((x,y))
        assert len(self.data)==phase+1

    def predict(self,state):
        self.net.load_state_dict(state,strict=True)
        return [torch.cat([self.net(p) for p in x.split(256)]) for x,y in self.data]

    @torch.no_grad()
    def capture(self,model):
        state=model.state_dict()
        self.steps.append(self.predict(state))
        for name,v in self.total.items():
            v.add_(state[name])

    @torch.no_grad()
    def finish(self,model):
        assert len(self.steps)==32
        state=model.state_dict()
        state.update({k:q/32 for k,q in self.total.items()})
        center=self.predict(state)
        result=[]
        for j,(_,y) in enumerate(self.data):
            logits=torch.stack([parts[j] for parts in self.steps])
            assert logits.shape==(32,1000,10) and torch.isfinite(logits).all() and torch.isfinite(center[j]).all()
            hit,within,cross=counts(logits,y,j)
            ensemble=counts(logits.mean(0),y,j)
            mat=counts(center[j],y,j)
            recent=hit.any(0)
            def summary(data):
                return [int(v.sum()) for v in data]
            result.append(dict(task=j+1,correct=hit.sum(-1).tolist(),within=within.sum(-1).tolist(),
                               cross=cross.sum(-1).tolist(),logits=summary(ensemble),matrix=summary(mat),
                               changing=int((recent&~hit.all(0)).sum()),never=int((~recent).sum()),
                               lost=int((~hit[-1]&recent).sum()),lost_cross=int((cross[-1]&recent).sum()),
                               fixed_cross=int(cross.all(0).sum()),correct_all=int(hit.all(0).sum())))
        return result
