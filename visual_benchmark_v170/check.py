"""Smoke checks of the actual entry points on random inputs. No benchmark images or labels."""
import contextlib
import json
import os
from pathlib import Path
import torch
from trial import Run,Steps,configure,init,progress


class RandomStream:
    def __init__(self,b,module):
        self.b=b
        self.module=module
        self.n_chunks=2
        self.level=0
        size=[224,32,32,32][b]
        self._task_schedule=[["photo","sketch"],[[0,1],[2,3]],[list(range(10)),list(range(10,20))]][min(2,b)]
        self._train_datasets=[]
        for i in range(2):
            x=torch.randn(64,3,size,size)
            y=torch.arange(64)%[7,2,10,10][b]+[0,2,10,10][b]*i
            ds=torch.utils.data.TensorDataset(x,y)
            self._train_datasets.append(torch.utils.data.Subset(ds,[j%64 for j in range(768)]))

    def set_level(self,level,batch_size):
        self.level=level
        return torch.utils.data.DataLoader(self.module.IndexedDataset(self._train_datasets[level]),batch_size=batch_size)

    def test_task(self,*args,**kw):
        return 0.

    test=test_task
    test_task_il=test_task


def smoke(n):
    b,reg,arm=[(0,0,1),(1,3,1),(2,0,1),(0,0,0),(1,3,0),(2,0,0),(0,2,1),(0,3,0),(0,1,0),
               (0,3,1),(1,3,1),(2,0,1),(3,3,1),(3,3,0)][n]
    job=[b,reg,0,1,arm]
    state=Run(job,"joint" if n<9 or n>=12 else "path")
    configure("development")
    conf,mod,runner=init(job,state.logger())
    conf.n_epochs=2
    conf.batch_size=32
    state.process=runner.get_optimizer
    runner.get_optimizer=state.build
    runner.tqdm=lambda epochs,**kw:Steps(state,epochs)
    def make(*a,**kw):
        task=state.task=RandomStream(b,mod)
        state.info=dict(sequence=task._task_schedule,train=[768,768])
        def valid(*args):
            loss=float(state.epochs)
            if loss<state.best_loss:
                state.best_loss=loss
                state.best_epoch=state.epochs
            if arm:
                state.opt.validation(loss)
            return loss
        task.valid_loss=valid
        return task
    runner.TASKS[conf.task]=make
    runner.main(conf)
    assert state.final is not None and len(state.stages)==2
    assert all(t["steps"]==48 and t["history"]>0 for t in state.stages)
    if b==2 and arm:
        assert state.stages[1]["selected_step"]==24
    return dict(ok=True,images=False,index=n,steps=sum(t["steps"] for t in state.stages),
                peak=state.peak,memory=state.stages[0]["history"])


if __name__=="__main__":
    n=int(os.environ["ROW"])
    with open(os.devnull,"w") as f,contextlib.redirect_stdout(f):
        result=smoke(n)
    Path(f"results/check-{n}.json").write_text(json.dumps(result)+"\n")
    progress("check complete",n,result["peak"])
