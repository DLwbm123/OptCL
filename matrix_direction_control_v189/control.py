"""Two local controls for the locked task-local update, without changing its source."""
import importlib.util
from pathlib import Path
import sys
import torch

here = Path(__file__).resolve().parent
source = here.parent/"matrix_signed_response_v185"
sys.path.insert(0,str(source))
spec = importlib.util.spec_from_file_location("trajectory",source/"trial.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from geometry import inner
from exposure import transform
from risk import constrained as original


class Identity:
    def __call__(self,x):
        return self

    def __matmul__(self,x):
        return x


unit = Identity()


def linear(g,w,w0,b,hb,eb,metric):
    assert eb is None
    return original(g,w,w0,b,hb,eb,unit)


def length(g,w,w0,b,hb,eb,metric):
    assert eb is None
    signed,stat = original(g,w,w0,b,hb,eb,metric)
    direction = transform(g,b,metric)
    r = inner(signed,signed).sqrt()
    z = inner(direction,direction).sqrt()
    step = direction*(r/z.clamp_min(1.e-20))
    cosine = inner(direction,signed)/(z*r).clamp_min(1.e-20)
    error = (inner(step,step).sqrt()-r).abs()
    return step,torch.cat((stat[:,:1], cosine.reshape(-1,1), -error.reshape(-1,1),
                           (r/z.clamp_min(1.e-20)).reshape(-1,1)),dim=-1)


class Matrix(core.Matrix):
    @torch.no_grad()
    def finish(self):
        data = core.Base.finish(self)
        records = []
        if self.stage:
            active, second, third, fourth, length, minus_work = (
                    self.op.measurements/self.op.calls).tolist()
            minimum = float(self.op.minimum)
            assert 0 < length <= 1.00001 and minus_work < 0 and minimum > -1.e-4
            assert 0 <= active <= 1.
            extra = (dict(cosine=second,mean_length_error=-third,step_ratio=fourth,
                          peak_length_error=-minimum) if self.state.rule=="length" else
                     dict(before=second,after=third,retained=fourth,violation=minimum))
            data["checks"].update(weight_ratio=length,active=active,**extra)
            eta2 = core.squared_schedule(data["lr"],data["selected_step"],self.plan)
            for p,h,w0,log in zip(self.params,self.h,self.start,self.constraints,strict=True):
                local,_,_ = core.exit_statistics(p.view_as(w0),w0,h,None)
                bound = eta2*p.numel()*float(h.trace())/log["price"]
                log.update(local=local, bound=bound)
                if self.state.rule=="linear":
                    assert local<=bound*1.001+1.e-7
        if self.stage+1<self.state.task.n_chunks:
            self.state.past,records = core.observe(self.model,self.params,
                    self.state.task._train_datasets[self.stage],
                    112487+13*self.state.job[3]+self.stage,self.plan,self.h,core.pool)
            data["optimizer_history"] = sum(b.nbytes for b in self.state.past)
        data.update(exposure=records,constraints=self.constraints)
        return data
