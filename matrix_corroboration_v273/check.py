"""Compare with dense, same-radius solutions, exercise the no-history path."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import Corroborated,AdaptiveMetric,combine,response,support


torch.set_num_threads(1)
torch.manual_seed(7122)
errors,excess,positive,accepted = [],[],0,0
for n in (3,12,35):
    for case in range(50):
        k = min(8,n)
        d = torch.randn(2+case%9,6,n,dtype=torch.float64)
        if case%4==0:
            d = d[:1].expand_as(d)
        if case%4==1:
            d = torch.stack([d[0],-d[0],.1*d[1]])
        d = d-d.mean(1,keepdim=True)
        a,e = d.sum(0),d.square().sum()
        w = support(a,e)
        expected = (d.flatten(1)@d.flatten(1).T).triu(1).sum()*2.
        assert abs(w-(expected/a.square().sum()).clamp(0.,1.))<5.e-13
        positive += int(w>0.)
        z = a/a.norm()
        x = d.flatten(0,1)
        c = x.T@x/e
        omega = torch.randn(n,k,dtype=z.dtype)/(k**.5)
        y = c@omega
        eye = torch.eye(k,dtype=z.dtype)
        low = y@torch.linalg.solve(omega.T@y+.001*eye,y.T)
        h = torch.linalg.solve(torch.eye(n,dtype=z.dtype)+16.*low,z.T).T
        target = torch.lerp(z,h/h.norm(),w)
        assert target.norm()>=.7071
        for rounds in (0,12,21):
            rot,t = response(z,omega,y,eye,16.,.001,rounds,.00035)
            b,s = combine(z,rot,w,t[1])
            if not bool(s[0]):
                assert torch.equal(z,b)
                continue
            accepted += 1
            err = (b-target/target.norm()).norm()
            if rounds==21:
                errors.append(float(err))
            excess.append(float(err-(2./.70)*w*t[4]))
            assert b.sum(0).norm()<1.e-12 and abs(b.norm()-1.)<1.e-13
            assert abs((b*target).sum()-target.norm())<1.e-6
            if not w:
                assert torch.equal(b,z)
assert max(errors)<1.e-10 and len(errors)==150 and max(excess)<1.e-11
assert not support(z*0.,e*0.) and torch.equal(combine(z,-z,torch.tensor(.5),t[1])[0],z)
print("150 systems, positive, accepted, max error, bound excess",
      positive,accepted,max(errors),max(excess))

for gate,strength in ((True,16.),(False,0.),(False,16.)):
    net = nn.Linear(19,7)
    other = deepcopy(net)
    active = Corroborated(net.parameters(),condition=gate,pressure=strength)
    orig = AdaptiveMetric(other.parameters(),condition=gate)
    for stage in range(2):
        for i in range(30):
            x = torch.randn(25,19)
            y = torch.randint(7,(25,))
            rng = torch.random.get_rng_state()
            for layer,opt in ((net,active),(other,orig)):
                opt.zero_grad()
                nn.functional.cross_entropy(layer(x),y).backward()
                opt.step()
            assert torch.equal(torch.random.get_rng_state(),rng)
            if gate or not strength:
                assert torch.equal(net.weight,other.weight)
            if i==11:
                resume = Corroborated(net.parameters())
                resume.load_state_dict(deepcopy(active.state_dict()))
                active = resume
        data = active.finish_task()
        orig.finish_task()
        if not gate and strength and not stage:
            rec = dict(zip(data["blend_fields"],data["blend"][0]))
            assert rec["active"]==rec["accepted"]==30. and rec["turn"]>0.
            assert max(rec[k] for k in ("peak_gap","peak_error","peak_objective","peak_uphill"))<.001
        else:
            assert "blend" not in data
        assert all("observed" not in st for st in active.state.values())
print("180 updates, six mid-stage reloads, deactivation, RNG and boundary passed")
