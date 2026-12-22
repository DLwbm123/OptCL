"""Single-device LLaVA v1.5 construction following the public CL-MoE launch files."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from transformers import CLIPVisionModel, LlamaForCausalLM

class Experts(nn.Module):
    """Top-2 routing. Upstream divides the configured rank among E experts."""
    def __init__(self,original,cfg):
        super().__init__()
        n,m=original.in_features,original.out_features
        self.frozen=original
        e=cfg["experts"]
        assert cfg["rank"]%e==0 and e==4 and cfg["top_k"]==2
        r=cfg["rank"]//e
        self.lora_router=nn.Linear(n,e,bias=False)
        self.lora_A=nn.ParameterList([nn.Parameter(torch.empty(r,n)) for i in range(e)])
        self.lora_B=nn.ParameterList([nn.Parameter(torch.zeros(m,r)) for i in range(e)])
        nn.init.normal_(self.lora_router.weight,std=.01)
        for w in self.lora_A:nn.init.normal_(w,std=.01)
        self.scale=cfg['alpha']/cfg['rank']
        self.drop=cfg['dropout']
        self.aux=None

    def forward(self,x):
        y=self.frozen(x)
        logits=self.lora_router(x)
        prob=logits.float().softmax(-1).to(logits.dtype)
        top,ids=prob.topk(2,dim=-1)
        top=top/top.sum(-1,keepdim=True)
        if self.training:
            flat=logits.reshape(-1,4)
            # Count the two assignments of each token, including pads.
            density=F.one_hot(flat.topk(2,dim=-1).indices,4).view(-1,4).float().mean(0)
            self.aux=(flat.softmax(-1).mean(0)*density).sum()*4
        for i,(a,b) in enumerate(zip(self.lora_A,self.lora_B)):
            weight=(top*(ids==i).float()).sum(-1,keepdim=True)
            z=F.linear(F.linear(F.dropout(x,self.drop,self.training),a),b)
            y=y+(z*self.scale*weight).to(y.dtype)
        return y

class VisualQA(nn.Module):
    def __init__(self,root,clip,cfg):
        super().__init__()
        local={"torch_dtype":torch.bfloat16,"local_files_only":True,"attn_implementation":"sdpa"}
        self.lm=LlamaForCausalLM.from_pretrained(str(root),**local).requires_grad_(False)
        self.vision=CLIPVisionModel.from_pretrained(str(clip),**local).requires_grad_(False)
        assert len(self.lm.model.layers)==32 and self.lm.config.hidden_size==4096
        assert self.vision.config.hidden_size==1024 and self.vision.config.image_size==336
        torch.manual_seed(cfg["seed"])
        self.experts=[]
        for layer in self.lm.model.layers:
            for key in ("gate_proj","up_proj","down_proj"):
                module=Experts(getattr(layer.mlp,key),cfg)
                setattr(layer.mlp,key,module)
                self.experts.append(module)
        # Task 1 upstream passes a Vicuna checkpoint, with no pretrain_mm_mlp_adapter.
        self.mm_projector=nn.Sequential(nn.Linear(1024,4096),nn.GELU(),nn.Linear(4096,4096))
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":True})
        self.lm.model._gradient_checkpointing_func=self.checkpoint_block
        self.terms=[]
        self.aux_weight=cfg["aux"]
        self.vision.eval()
        assert len(self.experts)==96 and all(p.dtype==torch.float32 for p in self.parameters() if p.requires_grad)

    def checkpoint_block(self,fn,x,*args):
        # Return each auxiliary term through the same autograd node as its residual.
        # This prevents backward from retaining recomputations of many layers at once.
        index=len(self.terms)
        modules=self.experts[3*index:3*index+3]
        assert len(modules)==3 and x.requires_grad
        def block(h):
            y,=fn(h,*args)
            aux=torch.stack([m.aux for m in modules])
            for m in modules:m.aux=None
            return y,aux
        hidden,aux=checkpoint(block,x,use_reentrant=True,preserve_rng_state=True)
        self.terms.append(aux)
        return (hidden,)

    def embeddings(self,batch):
        ids,mask,labels,indices,pixels=batch
        with torch.no_grad():
            patches=self.vision(pixels.to(torch.bfloat16),output_hidden_states=True).hidden_states[-2][:,1:,:]
            tok=self.lm.model.embed_tokens(ids)
            tok=tok.masked_fill((mask==0).unsqueeze(-1),0.)
        image=self.mm_projector(patches)
        return tok.scatter(1,indices[:,:,None].expand_as(image),image.to(tok.dtype))

    def forward(self,batch):
        _,mask,labels,_,_=batch
        embs=self.embeddings(batch)
        # Right padding is always after the supervised positions, so causal SDPA
        # can omit a materialized padding mask. Only score non-ignored targets.
        hidden=self.lm.model(inputs_embeds=embs,use_cache=False).last_hidden_state
        targets=labels[:,1:]
        valid=targets.ne(-100)
        logits=self.lm.lm_head(hidden[:,:-1,:][valid])
        ce=F.cross_entropy(logits.float(),targets[valid])
        assert len(self.terms)==32
        aux=torch.cat(self.terms).mean()
        self.terms.clear()
        return ce,aux

    def clear_aux(self):
        self.terms.clear()
        for module in self.experts:module.aux=None
