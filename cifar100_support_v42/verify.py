"""Check the equal-moments identity and the historical second moment contraction."""
import torch
from control import Controller, Moments

torch.manual_seed(8160)
torch.set_num_threads(1)
errors = []
for _ in range(80):
    x = torch.randn(128,32).double()
    old = torch.randn(256,32).double()+0.2
    y = torch.randn(128,20).double()
    head = torch.randn(30,32).double()
    controller = Controller(x)
    w,b,_ = controller.decompose(y)
    bank = Moments()
    bank.add(old[:64])
    bank.add(old[64:])
    actual = (old@w+b).square().sum()/len(old)
    errors.append(abs(float(actual-bank.energy(w,b)))/float(actual))
    bank = Moments()
    bank.add(x)
    report = controller.measure(x+torch.randn_like(x),head,bank)
    errors.append(abs(float(report["support"]/report["local"])-1))
assert max(errors)<1e-11
print("80 moment pairs, max relative error", max(errors))
