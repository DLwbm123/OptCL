"""Seven attention/feed-forward projections per frozen decoder layer."""
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


class Bank(nn.Module):
    """Keep separate rank-4 trainable matrices. Concatenate for the two GEMMs only."""
    def __init__(self, original, cfg):
        super().__init__()
        self.base = original
        n, m = original.in_features, original.out_features
        self.e, self.r, self.top = cfg["experts"], cfg["rank"], cfg["top_k"]
        assert cfg["dropout"] == 0 and (self.e, self.r, self.top) == (8, 4, 2)
        self.mult = cfg["alpha"] / self.r
        self.route = nn.Parameter(torch.empty(self.e, n))
        self.a = nn.ParameterList([nn.Parameter(torch.empty(self.r, n)) for _ in range(self.e)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(m, self.r)) for _ in range(self.e)])
        nn.init.normal_(self.route, std=.01)
        for x in self.a:
            nn.init.normal_(x, std=.01)
        self.mask = self.aux = self.cached = None

    def weights(self):
        # Inference cache is cleared before training. Optimizer inputs stay separate.
        return (self.route.bfloat16(), torch.cat(list(self.a), 0).bfloat16(),
                torch.cat(list(self.b), 1).bfloat16())

    def forward(self, x):
        assert x.dtype == torch.bfloat16
        route, a, b = self.weights() if self.cached is None else self.cached
        scores = F.linear(x, route).float()
        top, ids = scores.topk(self.top, dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, ids, top.softmax(-1))
        if self.training:
            assert self.cached is None and self.mask is not None
            # A mask of mass one per sequence keeps the penalty invariant to padding.
            assignments = torch.zeros_like(scores).scatter_(-1, ids, 1. / self.top)
            load = (assignments * self.mask).sum(1)
            probs = (scores.softmax(-1) * self.mask).sum(1)
            self.aux = (load * probs).sum(-1).mean() * self.e
        z = F.linear(x, a).unflatten(-1, (self.e, self.r))
        z = (z * weights.to(x.dtype).unsqueeze(-1)).flatten(-2)
        return self.base(x) + F.linear(z, b) * self.mult


def build(path, cfg):
    net = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True,
        trust_remote_code=False).requires_grad_(False)
    assert net.config.model_type == "qwen2" and len(net.model.layers) == 28
    assert sum(p.numel() for p in net.parameters()) == 7615616512
    torch.manual_seed(cfg["seed"])
    banks = []
    for layer in net.model.layers:
        for mod, names in ((layer.self_attn, ("q", "k", "v", "o")),
                           (layer.mlp, ("gate", "up", "down"))):
            for name in names:
                key = name + "_proj"
                item = Bank(getattr(mod, key), cfg)
                setattr(mod, key, item)
                banks.append(item)
    net = net.cuda()
    params = [p for p in net.parameters() if p.requires_grad]
    assert len(banks) == 196 and len(params) == 3332
    assert sum(p.numel() for p in params) == 89800704
    assert all(p.dtype == torch.float32 and p.ndim == 2 for p in params)
    return net, banks, params


@contextmanager
def decoding(net, banks):
    net.eval()
    try:
        for layer in banks:
            layer.cached = layer.weights()
        yield
    finally:
        for layer in banks:
            layer.cached = None
        net.train()


def backward(net, banks, items, tok, cfg, group_tokens, group_size):
    width = max(len(src) + len(tgt) for src, tgt in items)
    ids, pos, rows, labels, lengths = [], [], [], [], []
    for i, (src, tgt) in enumerate(items):
        length = len(src) + len(tgt)
        lengths.append(length)
        ids.append(src + tgt + [tok.pad_token_id]*(width-length))
        rows.extend([i]*len(tgt))
        pos.extend(range(len(src)-1, length-1))
        labels.extend(tgt)
    device = "cuda"
    lens = torch.tensor(lengths, device=device)[:, None]
    valid = torch.arange(width, device=device)[None, :] < lens
    mask = (valid.float()/lens).unsqueeze(-1)
    for layer in banks:
        layer.mask = mask
    # Right padding is downstream of all targets in causal attention.
    hidden = net.model(input_ids=torch.tensor(ids, device=device), use_cache=False).last_hidden_state
    logits = net.lm_head(hidden[torch.tensor(rows, device=device), torch.tensor(pos, device=device)])
    ce = F.cross_entropy(logits.float(), torch.tensor(labels, device=device), reduction="sum") / group_tokens
    aux = torch.stack([layer.aux for layer in banks]).mean() * len(items) / group_size
    for layer in banks:
        layer.aux = layer.mask = None
    (ce + cfg["aux"]*aux).backward()
    return torch.stack([ce.detach(), aux.detach()])
