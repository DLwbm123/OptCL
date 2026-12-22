"""Aggregate prompt lengths and illustrate the scale of fixed-model sampling variation."""
import json
from math import comb
import os
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
prev=here.parent/"matrix_instruction_pair_v331"
sys.path.insert(0,str(prev))


def summarize(tok,task,kind,pairs):
    questions,answers=zip(*pairs)
    lengths=[len(tok(t.strip(),add_special_tokens=False).input_ids) for t in answers]
    return dict(task=task,split=kind,questions=len(pairs),
                instruction=sum("single word or phrase" in q.lower() for q in questions),
                mean_answer_tokens_excluding_eos=mean(lengths),max_answer_tokens=max(lengths),
                single_word=sum(len(t.strip().split())==1 for t in answers))


def lower_tail(n,rate,draws,observed):
    # Conditional illustration for one *fixed* full-set prediction vector.
    counts=[i for i in range(n+1) if round(100*i/n,2)==rate]
    assert len(counts)==1
    total=counts[0]
    tail=sum(comb(total,x)*comb(n-total,draws-x) for x in range(observed+1))/comb(n,draws)
    return dict(n=n,assumed_percent=rate,hypothetical_full_hits=total,draws=draws,
                mean_if_same_model=draws*total/n,observed=observed,lower_tail=tail)


def run():
    from inputs import Processor
    from stream import build
    cfg=json.loads((here/'plan.json').read_text())
    root=Path(os.environ.get("ASSETS",prev/"assets")).resolve()
    tokenizer=Processor(root,Path(os.environ["CLIP_DIR"]),cfg).tokenizer
    out=[]
    for k,name in enumerate(cfg['tasks']):
        batches,ev=build(cfg,root,k)
        dialogs=[row["conversations"] for two in batches for half in two for row in half]
        pairs=[(q["value"],a["value"]) for d in dialogs for q,a in zip(d[::2],d[1::2],strict=True)]
        n=len(json.loads((root/'qa'/f'test_q_{name}.json').read_text()))
        alltest=[(r['text'],r['answer']) for r in ev]
        out.append(dict(train=summarize(tokenizer,name,"train",pairs),test=summarize(tokenizer,name,"test",alltest),
                        thought_experiment=lower_tail(n,[57.72,41.60][k],len(ev),[0,4][k])))
    return out


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
