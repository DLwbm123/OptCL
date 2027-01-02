"""One model/optimizer trajectory. Inputs and generations never enter the result files."""
from pathlib import Path
import gc
import json
import os
import sys
import time
import random
import math
import statistics

here = Path(__file__).resolve().parent
os.chdir(here)
sys.path.insert(0, str(here.parent))
sys.path.insert(0, str(here / "vendor"))
sys.path.insert(0, str(here.parent / "matrix_instruction_pair_v331" / "assets"))
sys.path.insert(0, str(here))
from records import config, verify, check_stage, storage

cfg = config()
row = int(os.environ["ROW"])
seed, rule = cfg["jobs"][row]
lane = int(os.environ["LANE"])
audit_run = os.environ.get("NUMERIC_CHECK", "0") == "1"
prefix = "strict-" if audit_run else ""
assert row in cfg["lanes"][lane]
print("imports", row, int(time.time()), flush=True)
import torch
from transformers import AutoTokenizer, GenerationConfig
from inputs import load, counts, blocks, steps, score, f1
from network import build, backward, decoding
from optim import continuous, reference, consolidate, bytes_used

result = here / "results" / f"{prefix}run-{row}.json"
resume = here / "work" / f"{prefix}resume-{row}.pt"
scratch = here / "work" / f"{prefix}next-{lane}.tmp"


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def persist(obj, target):
    partial = target.with_suffix(".tmp")
    with partial.open("w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    os.replace(partial, target)


@torch.inference_mode()
def evaluate(net, banks, tests, tok):
    t = sync()
    generation = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                  max_new_tokens=cfg["max_target"],
                                  pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                  bos_token_id=tok.bos_token_id)
    outputs = []
    with decoding(net, banks):
        for test in tests:
            start = sync()
            records = [None]*len(test)
            for batch in blocks(test, cfg, False):
                width = max(len(test[i][0]) for i in batch)
                ids, mask = [], []
                for i in batch:
                    prompt = test[i][0]
                    pad = width - len(prompt)
                    ids.append([tok.pad_token_id]*pad + prompt)
                    mask.append([0]*pad + [1]*len(prompt))
                sequences = net.generate(input_ids=torch.tensor(ids, device="cuda"),
                                         attention_mask=torch.tensor(mask, device="cuda"),
                                         generation_config=generation)
                for i, answer in zip(batch, sequences[:, width:].tolist(), strict=True):
                    eos = tok.eos_token_id
                    terminated = eos in answer
                    if terminated:
                        answer = answer[:answer.index(eos)]
                    pred = tok.decode(answer, skip_special_tokens=True)
                    counted, first = score(pred, test[i][1])
                    records[i] = [*counted, *first, len(answer), int(terminated)]
            elapsed = sync() - start
            outputs.append(dict(n=len(records), counts=records, seconds=elapsed,
                                mean=statistics.mean(f1(x[:3]) for x in records)))
            print("evaluated", len(tests), len(outputs), len(records), round(elapsed, 2), flush=True)
    return outputs, sync() - t


def checkpoint(params, optimizer, saved, record):
    # Only training state from this private working directory can be restored.
    state = dict(cfg=cfg, row=row, record=record,
                 weights=[p.detach() for p in params],
                 optimizer=optimizer.state_dict() if rule != "fogo" else None, saved=saved,
                 cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state())
    size = bytes_used(state)
    assert size < 7_300_000_000, size
    storage(here, cfg, extra=size+100_000_000)
    torch.save(state, scratch)
    assert scratch.stat().st_size < 7_500_000_000
    os.replace(scratch, resume)
    print("checkpoint", row, len(record["stages"]), resume.stat().st_size, flush=True)


def restore(params, opt):
    obj = torch.load(resume, weights_only=False, map_location="cpu" if rule != "fogo" else None)
    assert obj["row"] == row and obj["cfg"] == cfg
    record = obj["record"]
    for k, s in enumerate(record["stages"]):
        check_stage(cfg, rule, k, s)
    with torch.no_grad():
        for a, b in zip(params, obj["weights"], strict=True):
            a.copy_(b)
    if rule != "fogo":
        opt.load_state_dict(obj["optimizer"])
    torch.set_rng_state(obj["cpu"].cpu())
    torch.cuda.set_rng_state(obj["gpu"].cpu())
    print("resumed", row, len(record["stages"]), flush=True)
    return record, obj["saved"]


def run():
    start = time.monotonic()
    torch.set_num_threads(1)
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == torch.cuda.device_count() == 1
    limit = cfg["gpu_limit_mib"] * 2**20
    free, total = torch.cuda.mem_get_info()
    assert free > (cfg["min_free_mib"] - 1200)*2**20 and limit < total
    torch.cuda.set_per_process_memory_fraction(limit / total)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if audit_run:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True, trust_remote_code=False)
    tasks, audit = load(cfg, tok)
    schedule = counts(tasks, cfg)
    print("inputs", row, sum(t["tokens"] for t in schedule), round(time.monotonic()-start, 2))
    net, banks, params = build("weights", cfg)
    net.train()
    base_params = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    opt = None if rule == "fogo" else continuous(params, rule, cfg)
    saved = None
    rec = dict(row=row, rule=rule, seed=seed, version=cfg["version"], backbone=cfg["backbone"],
               base_params=base_params, trainable=sum(p.numel() for p in params),
               matrices=len(params), banks=len(banks), device=torch.cuda.get_device_name(),
               audit=audit, schedule=schedule, stages=[], lr=cfg["lr"][rule])
    if audit_run:
        rec["deterministic"] = torch.are_deterministic_algorithms_enabled()
        assert rec["deterministic"]
    print("loaded", row, rec["trainable"], round(sync()-start, 2), flush=True)
    if resume.is_file():
        rec, saved = restore(params, opt)
    tick = sum(t["steps"] for t in rec["stages"])
    for k in range(len(rec["stages"]), len(tasks)):
        storage(here, cfg)
        train = tasks[k][0]
        task_start = sync()
        if rule == "fogo":
            opt = reference(net, params, cfg, k, saved)
            saved = None
        print("train", row, k, tick, int(time.time()), flush=True)
        nsteps, num_micro, tokens = 0, 0, 0
        epochs = []
        step_seconds = 0.
        for epoch in range(cfg["epochs"]):
            t0 = sync()
            losses = []
            for group in steps(train, k, epoch, cfg):
                opt.zero_grad(set_to_none=True)
                n = sum(len(y) for _, y in group)
                values = []
                for ids in blocks(group, cfg, True):
                    items = [group[i] for i in ids]
                    values.append(backward(net, banks, items, tok, cfg, n, len(group)))
                num_micro += len(values)
                tokens += n
                if not nsteps:
                    assert all(p.grad is not None and p.grad.isfinite().all().item() for p in params)
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"], error_if_nonfinite=True)
                ce, aux, g = torch.cat((torch.stack(values).sum(0), norm.reshape(1))).tolist()
                assert all(math.isfinite(x) for x in (ce, aux, g))
                t = sync()
                opt.step()
                dt = sync() - t
                step_seconds += dt
                tick += 1
                nsteps += 1
                if tick == 1:
                    rec["initial"] = [ce, aux, g]
                losses.append((ce, aux, g))
                if nsteps in (1, 5) or nsteps % 20 == 0 or tick in (40, 45):
                    print("progress", row, k, nsteps, tick, round(ce, 5), round(g, 5),
                          round(dt, 3), round(sync()-task_start, 1),
                          torch.cuda.max_memory_allocated()//2**20, flush=True)
            averages = [statistics.mean(x) for x in zip(*losses)]
            epochs.append(dict(epoch=epoch+1, steps=len(losses), means=averages, seconds=sync()-t0))
            print("epoch", row, k, epoch+1, nsteps, round(averages[0], 5),
                  round(epochs[-1]["seconds"], 2), flush=True)
        assert (nsteps, num_micro, tokens) == tuple(schedule[k][v] for v in ("steps","micro","answers"))
        if rule == "response":
            assert opt.param_groups[0]["tick"] == tick
        opt.zero_grad(set_to_none=True)
        frozen = 0
        if rule == "fogo":
            saved, frozen = consolidate(opt)
        training = sync() - task_start
        memory = bytes_used([opt.state, saved])
        if rule == "fogo":
            opt = None
            gc.collect()
        estimates, evaluation = evaluate(net, banks, [p[1] for p in tasks[:k+1]], tok)
        entry = dict(stage=k, task=cfg["order"][k], steps=nsteps, epochs=epochs,
                     training=training, updates=step_seconds, evaluations=estimates, evaluation=evaluation,
                     frozen=frozen, state_bytes=memory, peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved(), tick=tick)
        check_stage(cfg, rule, k, entry)
        rec["stages"].append(entry)
        persist(rec, here / "work" / f"{prefix}partial-{row}.json")
        print("stage", row, k+1, tick, round(training, 2), round(evaluation, 2),
              [round(x["mean"], 2) for x in estimates], memory, flush=True)
        if k in ((4,) if audit_run else (2, 4, 6)):
            checkpoint(params, opt, saved, rec)
    assert tick == cfg["steps"]
    rec["active_seconds"] = sum(z["training"] + z["evaluation"] for z in rec["stages"])
    assert not result.exists()
    verify(cfg, row, rec)
    persist(rec, result)
    print("done", row, round(sync()-start, 2), int(time.time()), flush=True)


if __name__ == "__main__":
    run()
