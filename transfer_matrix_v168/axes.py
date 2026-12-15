"""Disaggregate the evaluator-only matrix energy measurements by DeiT tensor family."""
from collections import defaultdict
from statistics import mean
from diagnose import read
from analyze import table, out


def family(name):
    if name=="trunk.conv_proj.weight":
        return "patch"
    sub=name.split("encoder_layer_")[-1].split(".",1)[-1]
    return {"mlp.0.weight":"expand","mlp.3.weight":"contract","self_attention.in_proj_weight":"qkv",
            "self_attention.out_proj.weight":"out"}[sub]


def families():
    fields = ("param_sq","drift_sq","projected_sq","gradient_sq","gradient_projected_sq","gradient_random_sq")
    energies=defaultdict(list)
    for row in read("layers"):
        if row["model"]!="transformer" or row["arm"]!="0" or not row["gradient_sq"]:
            continue
        energies[int(row["stage"]),int(row["pair"]),family(row["name"])].append([float(row[z]) for z in fields])
    output=[]
    for t in [2,5,10]:
        for p in [0,1]:
            gs=sum(v[3] for (i,j,k),values in energies.items() if (i,j)==(t,p) for v in values)
            for key in ["patch","qkv","out","expand","contract"]:
                w,b,c,d,e,f=map(sum,zip(*energies[t,p,key]))
                assert len(energies[t,p,key])==(1 if key=="patch" else 12)
                output.append(dict(stage=t,pair=p,family=key,relative=(b/w)**.5,
                                drift_cover=100*c/b,gradient_cover=100*e/d,
                                random_cover=100*f/d,gradient_share=100*d/gs))
    table(out/"families-0.csv",output)
    return output


if __name__=="__main__":
    families()
