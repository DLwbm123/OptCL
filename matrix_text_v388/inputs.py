"""Fixed prompts, per-task batches and reference scoring for the eight-task stream."""
import json
import math
import random
import re
from functools import lru_cache
from pathlib import Path
from nltk.stem.porter import PorterStemmer


def load(cfg, tok, path=Path("data")):
    tasks = []
    stats = []
    ids, texts = [set(), set()], [set(), set()]
    assert tok.eos_token_id == tok.pad_token_id == 151643
    suffix = "\nOutput: "
    for k, tag in enumerate(cfg["order"]):
        parts = []
        for j, key in enumerate(("train", "test")):
            data = json.loads((path / (tag + "_" + key + ".json")).read_text())
            definition = data["Definition"]
            if isinstance(definition, list):
                definition = definition[0]
            prefix = "Definition: " + definition.strip() + "\n\nNow complete the following example -\nInput: "
            examples = []
            trunc = trunc_target = multi = 0
            for num, x in enumerate(data["Instances"]):
                ids[j].add(x["id"])
                texts[j].add(x["input"])
                refs = x["output"] if isinstance(x["output"], list) else [x["output"]]
                assert refs and all(isinstance(t, str) and t.strip() for t in refs)
                multi += len(refs) > 1
                prompt = prefix + x["input"] + suffix
                src = tok.encode(prompt, add_special_tokens=False)
                if len(src) > cfg["max_source"]:
                    n = cfg["tail"]
                    assert 0 < n < cfg["max_source"]
                    src = src[:cfg["max_source"]-n] + src[-n:]
                    trunc += 1
                assert len(src) > 0
                if j == 0:
                    target = tok.encode(refs[0], add_special_tokens=False)
                    trunc_target += len(target) + 1 > cfg["max_target"]
                    target = target[:cfg["max_target"] - 1] + [tok.eos_token_id]
                    examples.append((src, target))
                else:
                    examples.append((src, refs))
            assert len(examples) == cfg[key][k]
            parts.append(examples)
            stats.append({"task": tag, "split": key, "examples": len(examples),
                          "truncated_prompts": trunc, "multi": multi,
                          "truncated_targets": trunc_target if j == 0 else None,
                          "input_tokens": sum(len(x[0]) for x in examples)})
        tasks.append(parts)
    assert not (texts[0] & texts[1] or ids[0] & ids[1])
    return tasks, stats


def steps(data, k, epoch, cfg):
    indices = list(range(len(data)))
    random.Random(cfg["seed"] + 1009*k + epoch).shuffle(indices)
    for a in range(0, len(indices), cfg["batch"]):
        yield [data[i] for i in indices[a:a+cfg["batch"]]]


def blocks(group, cfg, training):
    """Pack only within an existing effective batch. Return original positions."""
    def size(i):
        x, y = group[i]
        return len(x) + (len(y) if training else 0)
    cap = cfg["train_tokens" if training else "eval_tokens"]
    limit = cfg["micro" if training else "eval_micro"]
    ids = sorted(range(len(group)), key=size, reverse=True)
    i = 0
    while i < len(ids):
        count = min(limit, cap // size(ids[i]))
        assert count >= 1
        yield ids[i:i+count]
        i += count


def counts(tasks, cfg):
    totals = []
    for k, (train, test) in enumerate(tasks):
        n = m = padded = real = supervised = 0
        for epoch in range(cfg["epochs"]):
            for group in steps(train, k, epoch, cfg):
                n += 1
                real += sum(len(x) + len(y) for x, y in group)
                supervised += sum(len(y) for _, y in group)
                for batch in blocks(group, cfg, True):
                    m += 1
                    padded += len(batch) * max(len(group[i][0]) + len(group[i][1]) for i in batch)
        assert n == cfg["epochs"] * math.ceil(len(train)/cfg["batch"])
        totals.append(dict(task=cfg["order"][k], steps=n, micro=m, tokens=real, padded=padded,
                           answers=supervised, eval_batches=sum(1 for _ in blocks(test, cfg, False))))
    assert sum(z["steps"] for z in totals) == cfg["steps"]
    return totals


stemmer = PorterStemmer()


@lru_cache(maxsize=50000)
def stem(t):
    return stemmer.stem(t) if len(t) > 3 else t


def words(s):
    return [stem(t) for t in re.findall("[a-z0-9]+", s.lower())]


def overlap(pred, ref):
    # LCS and two lengths, enough to reproduce the per-example F1 without text.
    row = [0] * (len(ref) + 1)
    for token in pred:
        last = 0
        for i, other in enumerate(ref, 1):
            prev = row[i]
            row[i] = last + 1 if token == other else max(row[i-1], prev)
            last = prev
    return row[-1], len(pred), len(ref)


def f1(counts):
    match, a, b = counts
    assert 0 <= match <= min(a, b)
    return 200.0 * match / max(a+b, 1)


def score(text, refs):
    pred = words(text)
    triples = [overlap(pred, words(r)) for r in refs]
    return max(triples, key=f1), triples[0]
