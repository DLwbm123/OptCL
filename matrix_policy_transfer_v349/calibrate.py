"""Run on disjoint initialization seeds. Retain timing and numerical checks, no returns."""
import time
import gc
import torch
from common import plan,resources,remaining,save
from control import World,Pair,make_update,count_steps,Trainer,U,B,D,gae,start_counter,generator
from simulation import Dynamics


def verify():
    # Two trajectories, one terminal in the first row. Only the other value bootstraps.
    r=torch.tensor([[2.,-1.],[.5,1.]],device=D)
    v=torch.tensor([[.25,-.5],[1.25,-1.]],device=D)
    done=torch.tensor([[True,False],[False,True]],device=D)
    t,a=gae(r,done,v,torch.tensor([1.,-2.],device=D))
    control=torch.tensor([[2.,-1.-.99+.99*.95*2],[.5+.99,1.]],device=D)
    torch.testing.assert_close(t,control)
    assert abs(a.std().item()-1.)<1.e-5
    # Check that replaying a captured graph advances the 32-step contrast counter.
    m,n=Pair(92385),Pair(92385)
    left,right=make_update(m,"full"),make_update(n,"full")
    g=generator(91657)
    params=list(zip(m.parameters(),n.parameters(),strict=True))
    for k in range(2):
        cap=None
        for i in range(67):
            for p,q in params:
                if i==0:
                    p.grad=torch.empty_like(p)
                    q.grad=torch.empty_like(q)
                p.grad.normal_(std=.01,generator=g)
                q.grad.copy_(p.grad)
            left.step()
            if i<3:
                right.step()
            else:
                if cap is None:
                    start_counter(right)
                    cap=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cap,stream=torch.cuda.current_stream()):
                        right.step()
                cap.replay()
        assert count_steps(left)==count_steps(right)==67
        for p,q in params:
            torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-6)
            if p.ndim==2:
                torch.testing.assert_close(left.state[p]["contrast"],right.state[q]["contrast"],atol=1e-7,rtol=1e-6)
                assert float(right.state[q]["balance"])==3.
        del cap
        assert left.finish_task()==right.finish_task()
    print("verified advantages and 134 captured/eager state transitions",flush=True)


def speed():
    verify()
    sim=Dynamics()
    w=World(sim)
    times={}
    for j,rule in enumerate(plan["rules"]):
        net=Pair(110012)
        opt=make_update(net,rule)
        measured=[]
        for stage in range(2):
            w.reset(plan["frictions"][stage],110015+stage)
            trainer=Trainer(w,net,opt,110013+stage)
            trainer.update()
            trainer.report(1)
            torch.cuda.synchronize()
            t=time.monotonic()
            for _ in range(5):
                trainer.update()
            trainer.report(5)
            torch.cuda.synchronize()
            taken=time.monotonic()-t
            assert count_steps(opt)==(6*U if rule!="tuned" else (stage+1)*6*U)
            del trainer
            if rule!="tuned":
                opt.finish_task()
            measured.append(5*B/taken)
            print("speed",j,stage,round(measured[-1],1),resources(),flush=True)
        times[rule]=measured
        del net,opt
        gc.collect()
    slow=min(x for values in times.values() for x in values)
    budget=int(slow*max(0,remaining()-120)*plan["training_fraction"]/len(times))
    n=next((x for x in plan["candidates"] if x<=budget),0)
    sample=dict(time=time.time(),speeds=times,minimum=slow,per_rule=budget,selected=n,
                eager_match=True,advantage_test=True,**resources())
    print("budget",sample,flush=True)
    save("results/timing.json",sample)
