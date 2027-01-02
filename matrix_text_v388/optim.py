"""Optimizer calls. ResponseAdam and AdamW maintain a single state across all stages."""
import torch


def continuous(params, rule, cfg):
    lr = cfg["lr"][rule]
    if rule == "response":
        from matrix_balanced_v375.response_adam import ResponseAdam
        obj = ResponseAdam(params, lr=lr, seed=cfg["optimizer_seed"])
        assert obj.param_groups[0]["gain"] == .05395185521001596
        return obj
    assert rule == "adamw"
    return torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"])


def reference(net, params, cfg, k, prev):
    from ref import FOGOForHF
    obj = FOGOForHF(params, lr=cfg["lr"]["fogo"], weight_decay=cfg["weight_decay"],
                    n_lm_layers=len(net.model.layers), min_fogo_dim=4)
    obj.register_param_tags(net)
    assert len(set(obj._stage_of(p) for p in params)) == 21
    assert all(obj._use_fogo(p, obj.param_groups[0]) for p in params)
    if prev is not None:
        obj.load_codebook_state_dict(prev)
    obj.set_task(k+1)
    obj.begin_task_snapshot()
    return obj


def consolidate(obj):
    obj.freeze_task_centroids()
    state = obj.codebook_state_dict()
    n = sum(s.centroids.shape[0] for cb in state["codebooks"].values() for s in cb.frozen_bank)
    assert n > 0
    return state, n


def bytes_used(value, seen=None):
    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(bytes_used(v, seen) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(bytes_used(v, seen) for v in value)
    if hasattr(value, "__dict__"):
        return bytes_used(vars(value), seen)
    return 0
