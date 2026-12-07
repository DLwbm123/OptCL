"""Run with Python, PyTorch and CUDA from an empty results directory."""
import csv
import gzip
import json
import os
import random
from pathlib import Path
from time import perf_counter

import torch
from observer import Memory, Partial, Whole

D,M,B,H=64,48,16,512
ARMS=('adam','whole','raw','white','oracle')


def stream(seed,case,warm,device):
    gen=torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(shape,generator=gen,dtype=torch.float64)
    axes=torch.linalg.qr(normal(D,3))[0].T.contiguous()
    if case=='coordinate':
        axes=torch.eye(D,dtype=torch.float64)[2:5]
    u,w,v=axes
    teacher=torch.linalg.qr(normal(M,3))[0].T.contiguous()*M**.5
    if case=='zero':
        teacher[:2].zero_()
    a,b,c=teacher
    weak=.1
    n=warm+H
    z=normal(n,B,2)
    x=z[:,:,:1]*u+weak*z[:,:,1:]*w
    y=z[:,:,:1]*a+z[:,:,1:]*b
    # Draw fresh examples of both types at every new step; permute before splitting.
    permutation=normal(H,B).argsort(dim=1)
    new=(permutation<B//2)[:,:,None]
    h=z[warm:,:,:1]
    x[warm:]=torch.where(new,h*(u+v),weak*h*w)
    y[warm:]=torch.where(new,2*h*c,h*b)
    y+=.05*normal(n,B,M)
    weight=normal(M,D)*0
    if case=='short_fit':
        weight=a[:,None]*u
    probe=torch.linalg.qr(torch.randn((D,2),generator=torch.Generator().manual_seed(105),dtype=torch.float64))[0]
    return tuple(t.to(device) for t in (x,y,weight,axes,teacher,probe))


def losses(W,axes,teacher):
    u,w,v=axes
    a,b,c=teacher
    return torch.stack(((W @ u-a).square().mean(),(.1*(W @ w)-b).square().mean(),
                        (W @ (u+v)-2*c).square().mean()))*.5


def cuda_sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def trial(data,seed,case,warm,arm,horizon=H,duplicate=False,partial_cls=Partial,audit=None):
    x,y,W0,axes,teacher,probe=data
    W=W0.clone()
    m=torch.zeros_like(W)
    v=torch.zeros_like(W)
    device=W.device
    mem=None
    if arm=='whole':
        mem=Whole(probe)
    elif arm in ('raw','white'):
        mem=partial_cls(probe,arm=='white')
    elif arm=='oracle':
        mem=Memory(probe)
        mem.probe=None
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    base_bytes=2*m.numel()*m.element_size()+16
    peak=base_bytes
    events=[]
    curve=[]
    hit=None
    hit_time=None
    protected=[False,False]
    cuda_sync(device)
    start=perf_counter()
    bookkeeping=0.
    first_gate = getattr(mem, "observe_first", None)
    for t in range(warm+horizon+1):
        if audit is not None:
            audit(t,W,mem)
        values=losses(W,axes,teacher).tolist()
        elapsed=perf_counter()-start-bookkeeping
        lu,lw,ln=values
        curve.append((t,lu,lw,ln,len(events)))
        if t==warm:
            switch=values
            coverage=(axes[:2] @ mem.u).square().sum(1).tolist() if mem else [0.,0.]
        if t>=warm and hit is None and ln<=.1 and lw<=.0025:
            hit,hit_time,old_at=t-warm,elapsed,lu
        if t==warm+horizon:
            break
        e=x[t] @ W.T-y[t]
        grad=e.T @ x[t]/(B*M)
        basis=None
        if isinstance(mem,(Whole,Partial)):
            observed=x[t] @ W.T-y[t] if duplicate and mem.previous is not None else e
            if first_gate is not None and mem.u.size(1)==0:
                basis=first_gate(t+1,x[t],observed,y[t],W)
            else:
                basis=mem.observe(t+1,x[t],observed,y[t])
        elif arm=='oracle':
            indices=[i for i in (0,1) if not protected[i] and values[i]<=.0025]
            if indices:
                basis=axes[indices].T
                for i in indices:
                    protected[i]=True
        m.mul_(.9).add_(grad,alpha=.1)
        v.mul_(.999).addcmul_(grad,grad,value=.001)
        W.addcdiv_(m,(v/(1-.999**(t+1))).sqrt()+1e-8,value=-.02/(1-.9**(t+1)))
        if mem:
            mem.protect(W)
            if basis is not None and first_gate is not None and mem.u.size(1)==0:
                basis=mem.check_write(W,t+1)
            if basis is not None:
                mem.admit(W,basis)
                cuda_sync(device)
                audit_start=perf_counter()
                for q in basis.T:
                    overlap=(axes[:2] @ q)
                    risk=None
                    if t+1<=warm and float(overlap.square().sum())>.999:
                        error=W @ q-(overlap[0]*teacher[0]+10*overlap[1]*teacher[1])
                        risk=float(.5*error.square().mean()/(overlap[0]**2+100*overlap[1]**2))
                    events.append((t+1,float(overlap[0]**2),float(overlap[1]**2),risk))
                bookkeeping+=perf_counter()-audit_start
            audit_start=perf_counter()
            peak=max(peak,base_bytes+mem.bytes())
            bookkeeping+=perf_counter()-audit_start
    if hit is None:
        hit,hit_time,old_at=horizon+1,elapsed,lu
    peak_gpu=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0
    row=dict(seed=seed,case=case,arm=arm,warm=warm,Lu_switch=switch[0],Lw_switch=switch[1],
             u_coverage=coverage[0],w_coverage=coverage[1],joint_step=hit,
             Lu_at_joint=old_at,passed=int(hit<=horizon and old_at<=.0025),
             ms=hit_time*1000,state_bytes=peak,peak_cuda_bytes=peak_gpu,
             promotions=json.dumps(events,separators=(',',':')))
    return row,curve


def selection(device):
    counts={s:0 for s in (64,96,128,160)}
    for seed in range(85000,85008):
        data=stream(seed,'main',160,device)
        _,curve=trial(data,seed,'main',160,'adam',horizon=0)
        for s in counts:
            counts[s]+=int(curve[s][1]<=.0025<curve[s][2])
    warm=next((s for s,count in counts.items() if count>=6),None)
    with open('selection.json','x') as f:
        json.dump(dict(counts=counts,warm=warm),f)
    return warm


def profile(device,warm):
    with open('reuse.csv','x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('repeat','seed','mode','ms'))
        # Use a nonzero-response ordinary A phase so the whole-fit gate can open.
        for rep in range(7):
            for seed in range(85000,85004):
                x,y,w,axes,teacher,probe=stream(seed,'main',warm,device)
                u,s,_=axes
                noise=y[:warm]-(x[:warm] @ u)[:,:,None]*teacher[0]-(10*(x[:warm] @ s))[:,:,None]*teacher[1]
                x[:warm]+=(9*(x[:warm] @ s))[:,:,None]*s
                y[:warm]=(x[:warm] @ u)[:,:,None]*teacher[0]+noise
                data=x,y,w,axes,teacher,probe
                order=[False,True]
                random.Random(100*rep+seed).shuffle(order)
                previous=None
                for dup in order:
                    cuda_sync(device)
                    started=perf_counter()
                    row,curve=trial(data,seed,'profile',warm,'whole',horizon=32,duplicate=dup)
                    cuda_sync(device)
                    ms=(perf_counter()-started)*1000
                    if previous is not None and previous!=(row['promotions'],curve):
                        raise RuntimeError('Residual reuse changed the trajectory')
                    previous=row['promotions'],curve
                    writer.writerow((rep,seed,'repeat' if dup else 'reuse',ms))


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    if list(Path.cwd().iterdir()):
        raise SystemExit('Use an empty results directory')
    torch.set_num_threads(1)
    device=torch.device('cuda:0')
    with open('runtime.json','x') as f:
        json.dump(dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(device),cuda=torch.version.cuda),f)
    phase=os.environ.get('RUN_PHASE','all')
    if phase in ('all','setup'):
        warm=selection(device)
        if warm is None:
            raise SystemExit('Calibration precondition failed; see selection.json')
        print('Frozen warmup',warm,flush=True)
        profile(device,warm)
        if phase=='setup':
            return
    elif phase=='part':
        warm=json.loads(Path('../setup/selection.json').read_text())['warm']
        if warm is None:
            raise SystemExit('Calibration precondition failed')
    else:
        raise ValueError('Unknown run phase')
    parts=2 if phase=='part' else 1
    part=int(os.environ.get('RUN_PART','0'))
    assert 0<=part<parts
    with open('evaluation.csv','x',newline='') as f, gzip.open('curves.csv.gz','xt',compresslevel=2,newline='') as g:
        writer=None
        curves=csv.writer(g)
        curves.writerow(('seed','case','arm','step','Lu','Lw','Lnew','slots'))
        for case in ('main','coordinate','zero','short_fit','offset'):
            seeds=range(86000,86064) if case=='main' else range(87000,87008)
            n=24 if case=='short_fit' else warm+5*(case=='offset')
            for seed in seeds[part::parts]:
                data=stream(seed,case,n,device)
                arms=list(ARMS)
                random.Random(seed).shuffle(arms)
                for arm in arms:
                    row,curve=trial(data,seed,case,n,arm)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    curves.writerows((seed,case,arm,*point) for point in curve)
                f.flush()
            print('Complete',case,flush=True)


if __name__=='__main__':
    main()
