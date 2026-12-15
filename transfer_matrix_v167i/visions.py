"""Same pretrained image adapters as the earlier matched comparison."""
from torch import nn
import torch
from transfer_pilot_v130.classification import Tiny


def initialize(kind,seed,base):
    if kind=="cnn":
        net = base.initialize(seed)
    else:
        assert kind=="transformer"
        torch.manual_seed(seed)
        net = Tiny().cuda()
    assert sum(map(len,base.group_weights(net)))=={"cnn":20,"transformer":49}[kind]
    return net


class ImageStep:
    """Keep v36 current-row views and map DeiT's token tensors to the auxiliary group."""
    def __init__(self, model, kind, arm, group, books, reference):
        self.aliases = []
        self.model = model
        if kind == "transformer":
            view = nn.Module()
            for key in ["conv1", "layer1", "layer2", "layer3", "layer4"]:
                view.add_module(key, nn.ParameterList())
            for name, p in model.trunk.named_parameters():
                if p.ndim == 3:
                    q = nn.Parameter(p.detach().view(-1))
                    self.aliases.append((p, q))
                    view.conv1.append(q)
                elif "encoder_layer_" in name:
                    number = int(name.split("encoder_layer_")[1].split(".")[0])
                    getattr(view, "layer"+str(1+number//3)).append(p)
                else:
                    view.conv1.append(p)
            view.fc = model.fc
            assert len(self.aliases) == 2
        else:
            view = model
        self.inner = reference(view, group, arm, books)
        self.param_groups = self.inner.opt.param_groups

    def zero_grad(self, **kwargs):
        self.inner.zero_grad()
        for p, _ in self.aliases:
            p.grad = None

    def step(self):
        for p, q in self.aliases:
            assert p.grad is not None
            q.grad = p.grad.reshape(-1)
        self.inner.step()

    def end(self,n):
        return self.inner.end(n)
