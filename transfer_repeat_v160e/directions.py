"""Track the first direction. Only the specified fixed control uses it again."""
import torch


def cosine(a,b):
    return float((a*b).sum()/((a.norm()*b.norm()).clamp_min(1.e-30)))


def policy():
    state={}

    def apply(name,step,k,proof,stats,terms):
        if not step:
            state.clear()
            state.update(first=k,certificate=proof,previous=k)
        first=state["first"]
        selected=first if name=="fixed" else k
        scales=proof["scale"]

        def gains(direction):
            return {s:float((direction*terms[s]).sum())/max(scales[s],1.e-30) for s in scales}

        original=gains(first)
        applied=gains(selected)
        log=dict(stats,initial_cosine=cosine(first,k),sequential_cosine=cosine(state["previous"],k),
                 first_minimum=min(original.values()),applied_minimum=min(applied.values()),
                 fresh_gain=proof["lower"],fresh_gap=proof["gap"],fixed_step=bool(name=="fixed" and step),
                 first_slopes=original,applied_slopes=applied)
        state["previous"]=k
        # Later fixed steps retain the first direction and its original eligibility.
        # Its local slopes may turn negative. Acceptance still uses exact finite scores.
        return selected,(state["certificate"] if name=="fixed" else proof),log

    return apply
