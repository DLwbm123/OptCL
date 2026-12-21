"""Independent KKT, norm, limiting-case and boundary checks."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import adjusted,CompetitionMetric,DualMetric

torch.manual_seed(313131)
torch.set_num_threads(1)
resids = []
for i in range(128):
    x = torch.randn(5,8,11,dtype=torch.double)
    x -= x.mean(1,keepdim=True)
    a,e = x.sum(0),x.square().sum()
    pressure = i/8.
    radius,noise = 2.,2.5
    z,n,b,gain = adjusted(a,e,radius,noise,pressure)
    h = noise*e.sqrt()/(radius*gain)
    multiplier = (a.norm()/radius-h).clamp_min(0.)
    err = (a+(h+multiplier)*z).norm()+abs(multiplier*(radius-z.norm()))
    resids.append(float(err))
    assert z.norm()<=radius+1.e-12
    torch.testing.assert_close(z,adjusted(a*7.,e*49.,radius,noise,pressure)[0])
assert max(resids)<1.e-11
assert not adjusted(a*0.,e*0.,2.,2.5,0.)[0].count_nonzero()

for c in (0.,.5):
    layer = nn.Linear(30,25)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(25,2)@torch.randn(2,30)*.05)
    twin = deepcopy(layer)
    memories = [{},{}]
    for t in range(3):
        head = nn.Linear(25,6)
        alt = deepcopy(head)
        new = CompetitionMetric([*layer.parameters(),*head.parameters()],coefficient=c,span=4)
        old = DualMetric([*twin.parameters(),*alt.parameters()],span=4)
        for op,state in zip((new,old),memories):
            op.state.update(state)
        for i in range(18):
            x = torch.randn(12,30)
            y = torch.randint(6,(12,))
            for m,w,op in ((layer,head,new),(twin,alt,old)):
                op.zero_grad()
                nn.functional.cross_entropy(w(m(x)),y).backward()
                op.step()
            if t==0 or c==0.:
                assert torch.equal(layer.weight,twin.weight) and torch.equal(head.weight,alt.weight)
            if i==9:
                other = CompetitionMetric([*layer.parameters(),*head.parameters()])
                other.load_state_dict(deepcopy(new.state_dict()))
                new = other
        r = new.finish_task()
        old.finish_task()
        assert len(r["response"])==1
        v = r["response"][0]
        assert v[-2]<=1.00001 and v[-1]<.001
        if t==0 or c==0.:
            assert v[1]==18. and v[4]==0.
        else:
            assert v[0]>0. and v[1]>18. and v[4]>0.
        memories = [{p:op.state[p] for p in m.parameters()} for op,m in ((new,layer),(old,twin))]
print("128 quadratic solutions, inactive branch and 6 restores passed",max(resids))
