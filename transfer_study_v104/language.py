"""Fixed vocabulary adapter. Only the training split of CLINC150 is consumed."""
from itertools import product
import json
from string import ascii_uppercase
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Factor(nn.Module):
    def __init__(self,base,rank,alpha):
        super().__init__()
        self.base = base
        self.scale = alpha/rank
        self.a = nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device))
        self.b = nn.Parameter(torch.empty(base.out_features,rank,device=base.weight.device))
        self.reset()

    @torch.no_grad()
    def reset(self):
        nn.init.kaiming_uniform_(self.a,a=5.**.5)
        self.b.zero_()

    def forward(self,x):
        y = self.base(x)
        change = F.linear(F.linear(x.float(),self.a),self.b)
        return y+(self.scale*change).to(y.dtype)


def install(model,depth,rank,alpha):
    model.requires_grad_(False)
    model.config.use_cache=False
    blocks = []
    for layer in model.model.layers[-depth:]:
        for name in ("q_proj","v_proj"):
            adapter=Factor(getattr(layer.self_attn,name),rank,alpha)
            setattr(layer.self_attn,name,adapter)
            blocks.append(adapter)
    model.eval()
    assert len(blocks)==2*depth
    return blocks


def last_scores(model,tokens,lengths):
    # Right padding has no influence on earlier tokens in a causal decoder.
    # Avoid a batch x time x vocabulary logits tensor.
    hidden = model.model(input_ids=tokens,use_cache=False).last_hidden_state
    rows = torch.arange(len(tokens),device=tokens.device)
    return model.lm_head(hidden[rows,lengths-1]).float()


def load_input(root,dev):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    alpha=[" "+a+b for a,b in product(ascii_uppercase,repeat=2)]
    spell=[s for s in alpha if len(tokenizer.encode(s,add_special_tokens=False))==1][:150]
    targets=[tokenizer.encode(s,add_special_tokens=False)[0] for s in spell]
    assert len(set(targets))==150
    assert all(tokenizer.encode("Label:"+s,add_special_tokens=False)==
               tokenizer.encode("Label:",add_special_tokens=False)+[target] for s,target in zip(spell,targets))
    rows=json.loads((root/"records.json").read_text())
    names,y = zip(*rows)
    y=np.array(y)
    assert len(set(text.lower() for text in names))==15000 and np.all(np.bincount(y)==100)
    messages=["User: "+text+"\nLabel:" for text in names]
    data=tokenizer(messages,add_special_tokens=False)["input_ids"]
    lens=np.array([len(t) for t in data])
    assert lens.max()<=128
    padded=torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in data],batch_first=True,padding_value=0)
    return (padded.to(dev),lens,torch.tensor(lens,device=dev),y,torch.tensor(targets,device=dev))


def partition(labels,order):
    rng=np.random.default_rng(891382)
    classes=np.random.default_rng(order).permutation(150).reshape(10,15)
    by_class=[rng.permutation(np.where(labels==c)[0]) for c in range(150)]
    train=[np.concatenate([by_class[c][:80] for c in g]) for g in classes]
    valid=[np.concatenate([by_class[c][80:] for c in g]) for g in classes]
    assert len(set(np.concatenate(train))&set(np.concatenate(valid)))==0
    assert len(np.unique(np.concatenate(train+valid)))==15000
    return classes,train,valid


class Language:
    def __init__(self,root,cfg,device="cuda"):
        from transformers import AutoModelForCausalLM
        self.device=device
        self.tokens,self.lens,self.lengths,self.labels,self.codes=load_input(root,device)
        self.model=AutoModelForCausalLM.from_pretrained(
            root,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",use_safetensors=True).to(device)
        self.blocks=install(self.model,cfg["depth"],cfg["rank"],cfg["alpha"])
        self.writable=tuple(p for p in self.model.parameters() if p.requires_grad)
        assert sum(p.numel() for p in self.writable)==cfg["trainable"]
        self.targets=self.codes[torch.as_tensor(self.labels,device=device)]
        self.cfg=cfg
        assert self.model.config.vocab_size==151936
        assert self.model.lm_head.weight is self.model.model.embed_tokens.weight
        assert not self.model.lm_head.weight.requires_grad
        self.frozen = [(p,p._version) for p in self.model.parameters() if not p.requires_grad]

    def reset(self,order,seed):
        torch.manual_seed(seed)
        for block in self.blocks:
            block.reset()
        self.classes,self.fit,self.valid=partition(self.labels,order)
        self.seed=seed
        self.lookup=torch.full((self.model.config.vocab_size,),-1,dtype=torch.long,device=self.device)
        self.by_order=self.codes[torch.as_tensor(self.classes.flatten(),device=self.device)]
        self.lookup[self.by_order]=torch.arange(150,device=self.device)
        self.opt=None

    def start(self,stage):
        self.stage=stage
        self.opt=torch.optim.AdamW(self.writable,lr=self.cfg["lr"],weight_decay=0.)
        self.panel_ids=self.fit[stage].reshape(15,80)[:,:self.cfg["panel_per_class"]].flatten()

    def scores(self,ids):
        n=int(self.lens[ids].max())
        index=torch.as_tensor(ids,device=self.device)
        return last_scores(self.model,self.tokens[index,:n],self.lengths[index]),self.targets[index]

    def loss(self,ids):
        return F.cross_entropy(*self.scores(ids))

    def observe(self):
        return self.loss(self.panel_ids)

    def epoch(self,ep):
        ids=self.fit[self.stage]
        order=np.random.default_rng(self.seed*10000+self.stage*100+ep).permutation(ids)
        step=0
        for i in range(0,len(order),self.cfg["batch"]):
            self.opt.zero_grad(set_to_none=True)
            loss=self.loss(order[i:i+self.cfg["batch"]])
            loss.backward()
            nn.utils.clip_grad_norm_(self.writable,1.,error_if_nonfinite=True)
            self.opt.step()
            step+=1
        self.opt.zero_grad(set_to_none=True)
        return step

    @torch.no_grad()
    def evaluate(self):
        assert all(not p.requires_grad and p._version==v for p,v in self.frozen)
        # Match the global argmax tie break, including for rounded BF16 scores.
        seen=self.by_order[:15*(self.stage+1)].sort().values
        group=[]
        for i,ids in enumerate(self.valid[:self.stage+1]):
            counts=torch.zeros(7,dtype=torch.float64,device=self.device)
            local=self.by_order[i*15:(i+1)*15].sort().values
            for b in range(0,len(ids),64):
                z,y=self.scores(ids[b:b+64])
                pred=z.argmax(1)
                token_group=self.lookup[pred]//15
                constrained=seen[z[:,seen].argmax(1)]
                inside=local[z[:,local].argmax(1)]
                counts+=torch.stack([(pred==y).sum(),(inside==y).sum(),(token_group!=i).sum(),
                                     (constrained==y).sum(),(token_group<0).sum(),
                                     (token_group>self.stage).sum(),F.cross_entropy(z,y,reduction="sum")]).double()
            cols=("seen","within","cross","restricted","outside","future","nll")
            entries=dict(zip(cols,(counts/len(ids)).tolist()))
            group.append({k:v if k=="nll" else 100*v for k,v in entries.items()})
        return dict(raw=group)

    @torch.no_grad()
    def counterfactual(self):
        return self.evaluate()["raw"]
