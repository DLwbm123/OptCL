"""Evaluate fresh copies on a holdout. The only state read from training is the model."""
import copy
import math
import torch


def unit(z):
    return z/z.norm().clamp_min(1e-24)


def alternatives(w,base,power):
    v=(w-base).reshape(w.shape[0],-1)
    d=v if v.shape[0]<=v.shape[1] else v.T
    norm=d.norm()
    # Start from the most energetic row, without global random number draws.
    r=d.square().sum(1).argmax().view(1)
    right=unit(d.index_select(0,r).T)
    for _ in range(power):
        left=unit(d@right)
        right=unit(d.T@left)
    part=(d@right)@right.T
    minus=unit(d-.5*part)*norm
    plus=unit(d+.5*part)*norm

    def restore(q):
        z=q if v.shape[0]<=v.shape[1] else q.T
        return base+z.reshape(w.shape)

    a,b=restore(minus),restore(plus)
    # Measure rounding at the parameters that are actually evaluated.
    errors=torch.stack([((p-base).norm()-norm).abs() for p in [a,b]])/norm.clamp_min(1e-18)
    return a,b,torch.stack([norm.square(),part.square().sum(),errors.max(),base.square().sum()])


class Readout:
    @torch.no_grad()
    def __init__(self,task,model,index,plan):
        self.stage=index+1
        self.plan=plan
        self.net=copy.deepcopy(model).eval().requires_grad_(False)
        self.start={k:x.detach().clone() for k,x in model.state_dict().items()}
        self.buffers=set(dict(model.named_buffers()))
        assert self.buffers and all(k.endswith(("running_mean","running_var","num_batches_tracked"))
                                    for k in self.buffers)
        self.matrix={k for k,p in model.named_parameters() if p.ndim>1}
        assert len(self.matrix)==22 and self.matrix.isdisjoint(self.buffers)
        self.data=[]
        for j,ds in enumerate(task._task_test_datasets[:self.stage]):
            ids=torch.as_tensor(ds.indices,dtype=torch.long)
            x=ds.dataset.fixed[ids]
            y=torch.tensor(ds.dataset.targets,dtype=torch.long)[ids].cuda()
            assert x.shape[0]==len(y)==1000 and (y//2==j).all()
            self.data.append((x.cuda(),y))
        assert len(self.data)==self.stage
        self.log=[dict(step=0,views={"entry":self.evaluate(self.start)})]

    @torch.no_grad()
    def evaluate(self,state):
        self.net.load_state_dict(state,strict=True)
        batch=[]
        for j,(x,y) in enumerate(self.data):
            scores=torch.cat([self.net(part) for part in x.split(256)],0)
            assert scores.shape==(1000,10)
            hit=scores.argmax(1)==y
            within=scores[:,2*j:2*j+2].argmax(1)==y%2
            right=scores.gather(1,y[:,None])[:,0]
            out=torch.cat([scores[:,:2*j],scores[:,2*j+2:]],1).amax(1)
            last=scores[:,2*self.stage-2:2*self.stage].amax(1)
            batch.append(torch.stack((hit.sum(),within.sum(),(within&~hit).sum(),(right-out).mean(),
                                      (right-last).mean(),(right-scores.gather(1,(y^1)[:,None])[:,0]).mean())))
        values=torch.stack(batch).tolist()
        result=[]
        for j,(n,k,c,gap,latest,inside) in enumerate(values,1):
            assert math.isfinite(gap+latest+inside) and n+c==k<=1000
            result.append(dict(task=j,hits=int(n),within=int(k),cross=int(c),gap=gap,
                               gap_current=latest if j<self.stage else None,gap_pair=inside))
        return result

    @torch.no_grad()
    def observe(self,step,model):
        now=model.state_dict()
        assert now.keys()==self.start.keys()
        reset=lambda group:{k:self.start[k] if k in group else x for k,x in now.items()}
        views={"actual":now,"start_bn":reset(self.buffers),"start_params":reset(now.keys()-self.buffers),
               "start_matrix":reset(self.matrix),"half":dict(now),"flatten":dict(now),"sharpen":dict(now)}
        recorded=[]
        for name in sorted(self.matrix):
            x,y=now[name],self.start[name]
            low,high,stats=alternatives(x,y,self.plan["power"])
            views["half"][name]=y+.5*(x-y)
            views["flatten"][name]=low
            views["sharpen"][name]=high
            recorded.append(stats)
        sizes=torch.stack(recorded).double()
        distance,top,_,scale=sizes.sum(0).tolist()
        err=sizes[:,2].amax().item()
        assert 0<distance and 0<=top<=distance*1.00001 and err<1e-4,(distance,top,err)
        assert list(views)==self.plan["views"]
        data={key:self.evaluate(members) for key,members in views.items()}
        self.log.append(dict(step=step,views=data,displacement=distance**.5,
                             relative=(distance/scale)**.5,top=top/distance,norm_error=err))
