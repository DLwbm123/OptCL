"""Question-matched differences with same-image questions kept together."""
from collections import defaultdict
import json
import math
from pathlib import Path

here=Path(__file__).resolve().parent


def image_errors(first,second,a,b):
    sample=json.loads((here/"results"/"sample.json").read_text())
    groups=[x["groups"] for x in sample["tasks"]]
    assert sample["train_test"]==0 and len(a)==len(b)==3
    ids=[groups[0],groups[0],groups[1]]
    diff=[]
    for x,y,image in zip(a,b,ids,strict=True):
        assert len(x["bits"])==len(y["bits"])==len(image)==256
        diff.append([100*(int(i)-int(j)) for i,j in zip(x["bits"],y["bits"],strict=True)])
    rows=[]
    for key,weights in [("learned",(1,0,0)),("old",(0,1,0)),("last",(0,0,1)),
                        ("ap",(0,.5,.5)),("drop",(1,-1,0)),("acquisition",(.5,0,.5))]:
        residual=defaultdict(float)
        effect=0.
        for w,d,im in zip(weights,diff,ids,strict=True):
            if not w:
                continue
            average=sum(d)/len(d)
            effect+=w*average
            for value,group in zip(d,im,strict=True):
                residual[group]+=w*(value-average)/len(d)
        n=len(residual)
        assert abs(sum(residual.values()))<1.e-8 and n>1
        se=math.sqrt(n/(n-1)*sum(x*x for x in residual.values()))
        rows.append(dict(left=first,right=second,metric=key,images=n,paired_change=effect,
                         conditional_image_se=se))
    return rows
