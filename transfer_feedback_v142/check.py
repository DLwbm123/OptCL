import torch
from feedback import Copy,state
torch.manual_seed(142)
for factory in (torch.optim.Adam,torch.optim.AdamW):
    ps=[torch.nn.Parameter(torch.randn(*d,device="cuda")) for d in [(3,5),(3,2,3,3),(6,)]]
    opt=factory(ps,lr=1e-3,weight_decay=0.)
    for i in range(1,30):
        for p in ps:
            p.grad=torch.tanh(p.detach())
        opt.step()
        if i==5:
            s=state(ps,opt,i)
            cp=Copy(ps,opt,s,i)
            alt=Copy(ps,opt,(s[0]+.05,s[1]*.8,s[2]*.9),i)
        if i>5:
            cp.step(ps)
            alt.step(ps)
            assert all(torch.equal(x,y) for x,y in zip(state(ps,opt,i),state(cp.params,cp.opt,i)))
            for k,beta in enumerate((.9,.999),1):
                diff=state(ps,opt,i)[k]-state(alt.params,alt.opt,i)[k]
                expected=s[k]*(.2 if k==1 else .1)*beta**(i-5)
                assert torch.allclose(diff,expected,atol=5e-7,rtol=1e-4)
print("both shared-gradient copies exactly match and the two state differences decay")
