"""The prediction heads receive the same trained weights in every endpoint."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vision_transformer import VisionTransformer
from safetensors.torch import load_file
from response_optimizer.cifar import Images, Sequence, initialize, epoch, score, expand
from transfer_study_v104.language import Language


def centered(z):
    return z.float() - z.float().mean(-1, keepdim=True)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = VisionTransformer(image_size=96, patch_size=16, num_layers=12,
                                      num_heads=3, hidden_dim=192, mlp_dim=768)
        self.trunk.heads = nn.Identity()
        self.fc = nn.Linear(192, 100)
        raw = load_file("resources/weights.safetensors")
        assert sum(p.numel() for p in raw.values()) == 5717416
        pos = raw.pop("pos_embed")
        patch = pos[:,1:].transpose(1,2).reshape(1,192,14,14)
        patch = F.interpolate(patch, (6,6), mode="bicubic", align_corners=False)
        converted = {"encoder.pos_embedding":torch.cat((pos[:,:1],patch.flatten(2).transpose(1,2)),1)}
        mapping = {"cls_token":"class_token", "patch_embed.proj":"conv_proj", "norm":"encoder.ln"}
        blocks = {"norm1":"ln_1","norm2":"ln_2","attn.proj":"self_attention.out_proj",
                  "mlp.fc1":"mlp.0","mlp.fc2":"mlp.3"}
        for name, value in raw.items():
            if name.startswith("head."):
                continue
            if name == "cls_token":
                key = mapping[name]
            else:
                sub, suffix = name.rsplit(".",1)
                if name.startswith("blocks."):
                    _, number, part = sub.split(".",2)
                    prefix = "encoder.layers.encoder_layer_"+number+"."
                    key = prefix + ("self_attention.in_proj_"+suffix if part=="attn.qkv"
                                    else blocks[part]+"."+suffix)
                else:
                    key = mapping[sub]+"."+suffix
            assert key not in converted
            converted[key] = value
        self.trunk.load_state_dict(converted,strict=True)

    def forward(self, x):
        return self.fc(self.trunk(x))


class Vision:
    def __init__(self,cfg,kind):
        self.seq = Sequence(Images("train"),cfg["order"])
        self.seed = cfg["seed"]
        self.cfg = cfg["vision"]
        if kind == "cnn":
            self.model = initialize(self.seed)
            end = self.model.layer4[-1]
        else:
            self.model = Tiny().cuda()
            end = self.model.trunk.encoder.layers[-2:]
        self.comp = tuple(end.parameters())
        other = set(self.comp) | set(self.model.fc.parameters())
        self.shared = tuple(p for p in self.model.parameters() if p not in other)

    def train(self,g):
        self.g = g
        m = self.model
        old = [p.detach().clone() for p in m.fc.parameters()]
        expand(m,10*g,self.seed)
        opt = torch.optim.Adam(m.parameters(),lr=self.cfg["lr"])
        for i in range(self.cfg["epochs"]):
            epoch(m,opt,self.seq,g,self.seed,i)
        opt.zero_grad(set_to_none=True)
        m.eval()
        if g:
            assert all(torch.equal(p[:10],v) for p,v in zip(m.fc.parameters(),old))
        ids = self.seq.fit[g]
        y = self.seq.lut[self.seq.train.y[ids]]
        self.panels = [torch.cat([ids[y==c][i*4:i*4+4] for c in range(10*g,10*g+10)])
                       for i in range(4)]
        self.head = [p.clone().detach() for p in m.fc.parameters()]
        return self.seq.steps*self.cfg["epochs"]

    def observe(self,i):
        x,_ = next(self.seq.train.batches(self.panels[i]))
        return centered(self.model(x)[:,-10:])

    @torch.no_grad()
    def evaluate(self):
        assert all(torch.equal(p,v) for p,v in zip(self.model.fc.parameters(),self.head))
        _,z,y = self.seq.evaluate(self.model,self.g)
        return [x["seen"] for x in score(z,y)]


class Text:
    def __init__(self,cfg):
        self.task = Language(Path.cwd().parent/"resources_v104",cfg["language"])
        self.task.reset(cfg["order"],cfg["seed"])
        self.comp = tuple(p for m in self.task.blocks[-4:] for p in (m.a,m.b))
        self.shared = tuple(p for p in self.task.writable if p not in set(self.comp))
        assert len(self.comp)==8 and len(self.shared)==24

    def train(self,g):
        t = self.task
        t.start(g)
        steps = sum(t.epoch(ep) for ep in range(t.cfg["epochs"]))
        self.ids = [t.panel_ids.reshape(15,4)[:,i] for i in range(4)]
        with torch.no_grad():
            self.columns = [t.scores(ids)[0].topk(32,dim=-1).indices for ids in self.ids]
        return steps

    def observe(self,i):
        z,_ = self.task.scores(self.ids[i])
        return centered(z.gather(1,self.columns[i]))

    def evaluate(self):
        return [x["seen"] for x in self.task.evaluate()["raw"]]
