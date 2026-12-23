"""GPU tensors over the Ant XML. Controls advance five RK4 steps."""
import torch
import mujoco
import mujoco_warp as mw
import warp as wp
from common import root, plan

D="cuda"

class Dynamics:
    def __init__(self):
        model=mujoco.MjModel.from_xml_path(str(root/"lib/model.xml"))
        assert (model.nq,model.nv,model.nu,model.nbody)==(15,14,8,14)
        assert abs(model.opt.timestep-.01)<1.e-9 and model.opt.integrator==mujoco.mjtIntegrator.mjINT_RK4
        self.n=plan["worlds"]
        self.dt=5*model.opt.timestep
        self.model=model
        self.m=mw.put_model(model)
        self.d=mw.make_data(model,nworld=self.n,nconmax=32,njmax=192)
        self.home=torch.as_tensor(model.qpos0,dtype=torch.float32,device=D).clone()
        for name in ("qpos","qvel","time","ctrl","qacc","qacc_warmstart","cfrc_ext","nacon","nefc","xipos"):
            setattr(self,name,wp.to_torch(getattr(self.d,name)))
        self.friction=wp.to_torch(self.m.geom_friction)
        assert self.friction.is_cuda and self.friction.shape[-1]==3
        assert self.qpos.shape==(self.n,15) and self.cfrc_ext.shape==(self.n,14,6)
        print("model",mujoco.__version__,self.n,self.m.opt.integrator,self.friction.shape,
              self.m.opt.iterations,self.m.opt.ls_iterations,flush=True)
        self.set_surface(plan["frictions"][0])
        self.capture()

    def set_surface(self,value):
        self.friction[...,0].fill_(value)
        self.friction[...,1:].fill_(.5)

    def capture(self):
        # Precompile once outside CUDA graph capture. Do not truncate the solver.
        mw.step(self.m,self.d)
        mw.rne_postconstraint(self.m,self.d)
        torch.cuda.synchronize()
        print("compiled RK4",flush=True)
        with wp.ScopedCapture() as cap:
            mw.step(self.m,self.d)
        self.physics=cap.graph
        with wp.ScopedCapture() as cap:
            mw.rne_postconstraint(self.m,self.d)
        self.forces=cap.graph

    def advance(self,actions):
        self.ctrl.copy_(actions)
        for _ in range(5):
            wp.capture_launch(self.physics)
        wp.capture_launch(self.forces)

    def reset_all(self):
        mw.reset_data(self.m,self.d)
        self.qpos.copy_(self.home.expand_as(self.qpos))
        self.qvel.zero_()
        self.qacc_warmstart.zero_()
        self.cfrc_ext.zero_()
        self.ctrl.zero_()
        self.time.zero_()

    def observe(self):
        return torch.cat((self.qpos[:,2:],self.qvel,self.cfrc_ext.flatten(1).clamp(-1.,1.)),1)
