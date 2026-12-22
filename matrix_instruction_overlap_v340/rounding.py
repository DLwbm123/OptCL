"""Post-hoc writeback diagnostic with synthetic steps on subsampled initial weights."""
import json
import math
from pathlib import Path
import signal
import torch

here=Path(__file__).resolve().parent


def run():
    signal.alarm(120)
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(340007)
    file=here.parent/'matrix_instruction_alignment_v335'/'assets'/'model.bin'
    params=torch.load(file,map_location='cpu',weights_only=True)
    r=json.loads((here/'results'/'run-0.json').read_text())
    group=r['branches'][2]['groups'][1]
    start=[params['model.mm_projector.'+name].float() for name in ('0.weight','2.weight')]
    assert [list(w.shape) for w in start]==[[4096,1024],[4096,4096]]
    n=65536
    weights=[]
    ratios=[]
    for w,scale in zip(start,(group["maximum"],group["minimum"]),strict=True):
        idx=torch.randint(w.numel(),(n,),generator=g)
        weights.append(w.flatten()[idx])
        ratios.append(group["rms"]*scale)
    result=[]
    total_signal=total_noise=0.
    for layer,(init,ratio) in enumerate(zip(weights,ratios,strict=True)):
        w=init.clone()
        dp64=init.double()
        signal_energy=error_energy=0.
        worst=0.
        max_index=None
        for step in r['branches'][2]['train']:
            delta=torch.randn(n,generator=g)
            delta=delta*(step["rate"]*ratio)/delta.square().mean().sqrt()
            after=w+delta
            signal_n=float(delta.double().square().sum())
            noise=float((after.double()-w.double()-delta.double()).square().sum())
            signal_energy+=signal_n
            error_energy+=noise
            if signal_n and math.sqrt(noise/signal_n)>worst:
                worst=math.sqrt(noise/signal_n)
                max_index=step["step"]
            w=after
            dp64+=delta.double()
        count=start[layer].numel()
        assert start[layer].norm().isfinite()
        total_signal+=signal_energy*count/n
        total_noise+=error_energy*count/n
        result.append(dict(layer=layer,size=count,sampled=n,nominal=ratio,
                    initial_rms=float(start[layer].double().norm()/math.sqrt(count)),
                    last_rate=step["rate"],last_delta=step["rate"]*ratio,
                    weighted_rms=math.sqrt(error_energy/signal_energy),worst=worst,worst_step=max_index,
                    net_error=float((w.double()-dp64).norm()/(init.double()-dp64).norm())))
    report=dict(seed=340007,method="synthetic Gaussian increments, no historical penalty",
                layers=result,combined=math.sqrt(total_noise/total_signal))
    data=json.dumps(report,indent=2,allow_nan=False)+'\n'
    assert len(data)<10000
    (here/'results'/'rounding.json').write_text(data)
    print(data)


if __name__=='__main__':
    run()
