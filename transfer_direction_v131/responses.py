"""Decision losses on the current training panel, with separate held-out diagnostics."""
import torch
from torch.nn import functional as F
from transfer_pilot_v130.classification import Text,Vision
from transfer_pilot_v130.dense import Segment,Policy,dice
from response_optimizer.cifar import score


def dense_loss(z,y):
    return F.binary_cross_entropy_with_logits(z,y) + 1-dice(z.sigmoid(),y).mean()


def successful_paths(task):
    # Fresh on-policy rollouts on the same 128 training contexts. The optimizer sees
    # only actions with positive sampled terminal reward, never the target actions.
    g=task.g
    with torch.no_grad():
        x,target=task.draw(g,task.cfg["steps"]*task.cfg["batch"],task.seed+g)
        assert torch.equal(x[:128],task.panel)
        x=x[:128].repeat_interleave(8,dim=0)
        target=target[:128].repeat_interleave(8,dim=0)
        gen=torch.Generator(device=x.device).manual_seed(task.seed+2000+g)
        def sample(prev):
            return torch.multinomial(task.logits(x,prev).softmax(1),1,generator=gen).flatten()
        a=sample(None)
        b=sample(a)
        reward=(a==target[:,0]) & (b==target[:,1])
        assert bool(reward.view(4,-1).any(1).all())
        return x,a,b,reward


def panel(task):
    if isinstance(task,Vision):
        def loss(i):
            x,label=next(task.seq.train.batches(task.panels[i]))
            return F.cross_entropy(task.model(x).float(),task.seq.lut[label])
    elif isinstance(task,Text):
        def loss(i):
            return task.task.loss(task.ids[i])
    elif isinstance(task,Segment):
        def loss(i):
            j=task.g*500+i*4
            return dense_loss(task.observe(i),task.y[j:j+4])
    else:
        assert isinstance(task,Policy)
        paths=successful_paths(task)
        def loss(i):
            x,a,b,reward=(v.chunk(4)[i] for v in paths)
            first=F.cross_entropy(task.logits(x),a,reduction="none")
            second=F.cross_entropy(task.logits(x,a),b,reduction="none")
            return ((first+second)*reward).mean()
    return loss


@torch.no_grad()
def heldout(task):
    # Called only after the parameters for all probes and selected actions are fixed.
    if isinstance(task,Vision):
        _,z,y=task.seq.evaluate(task.model,1)
        ans=[r["seen"] for r in score(z,y)]
        loss=float(F.cross_entropy(z[:500],y[:500]))
        restricted=float(F.cross_entropy(z[:500,:10],y[:500]))
    elif isinstance(task,Text):
        r=task.task.evaluate()["raw"]
        ans=[u["seen"] for u in r]
        loss=restricted=r[0]["nll"]
    elif isinstance(task,Segment):
        ans=task.evaluate()
        vals=[dense_loss(task.net(task.x[i:i+20]),task.y[i:i+20])
              for i in range(400,500,20)]
        loss=restricted=float(torch.stack(vals).mean())
    else:
        ans=task.evaluate()
        loss=restricted=1.-ans[0]/100.
    return dict(old=ans[0],new=ans[1],loss=loss,restricted=restricted)
