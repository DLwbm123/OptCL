"""Small dense-output and two-decision policy problems. No inference task index."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def block(n,m):
    return nn.Sequential(nn.Conv2d(n,m,3,padding=1),nn.GroupNorm(4,m),nn.SiLU(),
                         nn.Conv2d(m,m,3,padding=1),nn.GroupNorm(4,m),nn.SiLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([block(3,16),block(16,32),block(32,64)])
        self.dec = nn.ModuleList([block(96,32),block(48,16),nn.Conv2d(16,1,1)])

    def forward(self,x):
        f = self.enc[0](x)
        m = self.enc[1](F.avg_pool2d(f,2))
        z = self.enc[2](F.avg_pool2d(m,2))
        for skip,layer in zip([m,f],self.dec):
            up = z.repeat_interleave(2,dim=2).repeat_interleave(2,dim=3)
            z = layer(torch.cat([skip,up],1))
        return self.dec[2](z)


def masks(order):
    with ZipFile("resources/masks.zip") as z:
        keys = lambda t: sorted(n.split("/")[-1] for n in z.namelist()
                                 if n.startswith("Kvasir-SEG/"+t+"/") and n.endswith(".jpg"))
        names = keys("images")
        assert names==keys("masks") and len(set(names))==1000
        def load(name,mask):
            path = "Kvasir-SEG/"+("masks/" if mask else "images/")+name
            with Image.open(BytesIO(z.read(path))) as im:
                interp = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
                return np.asarray(im.convert("L" if mask else "RGB").resize((96,96),interp))
        order = np.random.default_rng(order).permutation(1000)
        x = torch.from_numpy(np.stack([load(names[i],False) for i in order])).cuda()
        y = torch.from_numpy(np.stack([load(names[i],True) for i in order])).cuda()
    x = x.permute(0,3,1,2).float()/255
    # Fixed simulated acquisition shift, with different images in both domains.
    x[500:] = x[500:].mean(1,keepdim=True).pow(.6).expand(-1,3,-1,-1).clone()
    return (x-.5)*2,(y[:,None]>=128).float()


def dice(p,y):
    p,y = p.flatten(1),y.flatten(1)
    return (2*(p*y).sum(1)+1e-6)/(p.sum(1)+y.sum(1)+1e-6)


class Segment:
    def __init__(self,cfg):
        self.x,self.y = masks(cfg["order"])
        self.net = UNet().cuda()
        self.shared = tuple(self.net.enc.parameters())
        self.comp = tuple(self.net.dec.parameters())
        self.cfg = cfg["segmentation"]
        self.seed = cfg["seed"]

    def train(self,g):
        self.g = g
        opt = torch.optim.Adam(self.net.parameters(),lr=self.cfg["lr"])
        gen = torch.Generator(device="cuda").manual_seed(self.seed+g)
        steps = 0
        self.net.train()
        for _ in range(self.cfg["epochs"]):
            for ix in torch.randperm(400,device="cuda",generator=gen).split(self.cfg["batch"]):
                idx = 500*g+ix
                y = self.y[idx]
                opt.zero_grad(set_to_none=True)
                z = self.net(self.x[idx])
                loss = F.binary_cross_entropy_with_logits(z,y)+1-dice(z.sigmoid(),y).mean()
                loss.backward()
                opt.step()
                steps += 1
        opt.zero_grad(set_to_none=True)
        self.net.eval()
        return steps

    def observe(self,i):
        j = 500*self.g+i*4
        return self.net(self.x[j:j+4])

    @torch.no_grad()
    def evaluate(self):
        scores = []
        for t in range(self.g+1):
            d = []
            for j in range(500*t+400,500*t+500,20):
                d.append(dice((self.net(self.x[j:j+20])>=0).float(),self.y[j:j+20]))
            scores.append(float(torch.cat(d).mean()*100))
        return scores


class Policy:
    """Two steps. Terminal reward one iff the two actions reach the correct quadrant."""
    def __init__(self,cfg):
        self.cfg = cfg["policy"]
        self.seed = cfg["seed"]
        self.encoder = nn.Sequential(nn.Linear(5,64),nn.Tanh()).cuda()
        self.actor = nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,2)).cuda()
        self.shared = tuple(self.encoder.parameters())
        self.comp = tuple(self.actor.parameters())
        self.dev = [self.draw(t,self.cfg["dev"],self.seed+300+t) for t in range(2)]

    def draw(self,g,n,seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn((n,2),generator=gen,device="cuda")
        # Context cue is a noisy scalar, not an explicit task ID.
        cue = torch.randn(n,1,generator=gen,device="cuda")*.45 + (2*g-1)
        goals = x if g==0 else torch.stack((-x[:,1],x[:,0]),dim=1)
        return torch.cat([x,cue],dim=1),(goals>0).long()

    def logits(self,x,previous=None):
        time = torch.full_like(x[:,0],float(previous is not None))
        branch = torch.zeros_like(time) if previous is None else 2*previous.float()-1
        obs = torch.cat([x,time[:,None],branch[:,None]],dim=1)
        return self.actor(self.encoder(obs))

    def train(self,g):
        self.g = g
        opt = torch.optim.Adam(self.shared+self.comp,lr=self.cfg["lr"])
        n = self.cfg["batch"]
        gen = torch.Generator(device="cuda").manual_seed(self.seed+1000+g)
        x,y = self.draw(g,self.cfg["steps"]*n,self.seed+g)
        self.panel = x[:n].clone()
        for u,target in zip(x.split(n),y.split(n)):
            opt.zero_grad(set_to_none=True)
            logp = 0.
            action = None
            reward = torch.ones(n,device="cuda")
            for t in range(2):
                log = self.logits(u,action).log_softmax(-1)
                action = torch.multinomial(log.detach().exp(),1,generator=gen).flatten()
                logp = logp + log.gather(1,action[:,None]).squeeze(1)
                reward = reward*(action==target[:,t])
            loss = -(reward*logp).mean()
            loss.backward()
            opt.step()
        opt.zero_grad(set_to_none=True)
        return self.cfg["steps"]

    def observe(self,i):
        x = self.panel.chunk(4)[i]
        first = torch.zeros(len(x),device="cuda")
        out = torch.cat([self.logits(x,u) for u in [None,first,first+1]])
        return out-out.mean(1,keepdim=True)

    @torch.no_grad()
    def evaluate(self):
        values = []
        for x,target in self.dev[:self.g+1]:
            p = self.logits(x).softmax(-1).gather(1,target[:,:1])
            q = self.logits(x,target[:,0]).softmax(-1).gather(1,target[:,1:])
            values.append(float((p*q).mean()*100))
        return values
