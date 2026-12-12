"""A unit-free objective with a bounded, closed-form compromise on a ray."""
import numpy as np
import torch
from response_optimizer.qp import box_minimum,gram
from pacs_shadow_v77.allocation import solve


def select(k,h,rule):
    q,g = k[1:,0],k[1:,1:]
    full,_ = box_minimum(np.diag(q),g)
    capacity = float(full@(2*q-g@full))
    burden = float(full@h@full)
    if capacity<=1.e-12*max(1.e-30,np.linalg.norm(k)):
        return np.zeros(3),dict(degenerate=True,a=[0.]*3,gap=0.,loss=0.,ray_value=0.)
    assert burden>0.
    curvature = float((full@g@full)/capacity)
    assert -1.e-8<=curvature<=1.+1.e-8
    curvature = np.clip(curvature,0.,1.)
    c = 2./(1.+curvature+np.sqrt((1.+curvature)**2+4*(1.-curvature)))
    ray = c*full
    current = k/capacity
    current[0,0] = 1.
    old = h/burden
    def values(a):
        z = np.r_[1.,-a]
        return [float(z@current@z),float(a@old@a)]
    optimum,r = solve(current,old)
    assert abs(max(values(ray))-c*c)<1.e-7
    assert r["loss"]<=c*c+1.e-6 and c*c<=(3.-np.sqrt(5))/2+1.e-8
    choice = dict(relative=optimum,ray=ray,half=np.full(3,.5))[rule]
    costs = values(choice)
    return choice,dict(degenerate=False,a=choice.tolist(),ideal=full.tolist(),
                        capacity=capacity,burden=burden,curvature=curvature,
                        fraction=c,ray_value=c*c,gap=r["gap"],optimum=r["loss"],
                        objectives=costs,loss=max(costs))


class Budget:
    def __init__(self,rule):
        self.rule=rule

    def __call__(self,rows,target,x,tri,history):
        z=torch.cat((target[None],rows))
        b=torch.cholesky_solve(x.T@z,tri)
        k=gram(z,z-x@b)
        k=((k+k.T)/2).cpu().numpy()
        h=gram(rows,rows).cpu().numpy()
        return select(k,h,self.rule)
