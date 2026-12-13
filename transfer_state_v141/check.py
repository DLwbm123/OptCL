"""Adam continuation and symmetric first/second moment split on small tensors."""
import torch
from state import state, restore, features, flat, mix, gram
torch.manual_seed(141)
def run(text):
    p=[torch.nn.Parameter(torch.randn(*shape,device="cuda")) for shape in [(4,5),(3,2,3,3),(3,)]]
    def start():
        factory=torch.optim.AdamW if text else torch.optim.Adam
        return factory(p,lr=2.e-4,weight_decay=0.)
    def advance(opt):
        for x in p:
            x.grad=x.detach().cos()
        opt.step()
    opt=start()
    for _ in range(7):
        advance(opt)
    s=state(p,opt,7)
    advance(opt)
    end=state(p,opt,8)
    for _ in range(2):
        opt=start()
        restore(p,opt,s,7)
        advance(opt)
        assert all(torch.equal(a,b) for a,b in zip(end,state(p,opt,8)))
    other=(s[0]+.1, s[1]*.85, s[2]*1.4)
    f,err=features(s,other,torch.zeros_like(s[0]).double(),7,opt.param_groups[0])
    assert err<1e-12 and torch.equal(mix("101",s,other)[1],s[1])
    assert len(gram(f))==4
for text in (True,False):
    run(text)
print("continuation and decomposition verified")
