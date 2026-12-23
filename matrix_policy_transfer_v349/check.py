"""Bounded timing, no policy training, no persistent sample storage."""
from common import setup,resources,save,plan
setup()
import time
import torch
import warp as wp
from simulation import Dynamics
s=torch.cuda.Stream()
with torch.cuda.stream(s), wp.ScopedStream(wp.stream_from_torch(s)):
    t=time.monotonic()
    env=Dynamics()
    print("compile took",round(time.monotonic()-t,3),resources(),flush=True)
    cmd=torch.zeros_like(env.ctrl)
    res=[]
    for mu in plan["frictions"][:2]:
        env.set_surface(mu)
        env.reset_all()
        torch.cuda.synchronize()
        a=time.monotonic()
        peak=torch.zeros(3,device="cuda")
        for i in range(128):
            env.advance(cmd)
            peak[0].copy_(torch.maximum(peak[0],env.nacon.max()))
            peak[1].copy_(torch.maximum(peak[1],env.nefc.max()))
            peak[2].copy_(torch.maximum(peak[2],env.cfrc_ext.abs().max()))
        torch.cuda.synchronize()
        elapsed=time.monotonic()-a
        check=dict(mu=mu,sps=128*env.n/elapsed,elapsed=elapsed,peaks=peak.tolist(),
                   time=env.time.mean().item(),z=env.qpos[:,2].mean().item(),**resources())
        print("simulation",check,flush=True)
        assert torch.isfinite(env.observe()).all().item()
        assert abs(check['time']-6.4)<1.e-3
        assert peak[0]<env.n*32 and peak[1]<192 and peak[2]>0
        res.append(check)
    save("results/simulation.json",res)
