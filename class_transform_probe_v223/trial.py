"""Exercise the upstream random training transforms, preserving the no-augmentation control."""
from pathlib import Path
import importlib.util
import pickle
import sys
from PIL import Image

here = Path(__file__).resolve().parent
previous = here.parent/"class_transfer_pair_v221"
spec = importlib.util.spec_from_file_location("transfer",previous/"trial.py")
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)
loop = transfer.loop


def setup(training,plan,original):
    assert not plan["standard"] and plan["development_only"]
    transfer.setup(training,plan,original)
    init = training.init
    def create(job,logger):
        cfg,task,runner = init(job,logger)
        # Pin the exact upstream transformation, bypassing only v170's no-aug adaptation.
        spec = importlib.util.spec_from_file_location("raw",task.__file__)
        raw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(raw)
        task.get_train_transform = raw.get_train_transform
        base = task.datasets.CIFAR100
        assert cfg.no_aug and not cfg.task_il_train and cfg.model=="RESNET18"
        class View(base):
            def __init__(self,root,train,download,transform):
                self.train = train
                self.transform = transform
                names = [type(t).__name__ for t in transform.transforms]
                assert names==(plan["transforms"] if train else ["ToTensor","Normalize"])
                fixed = raw.get_test_transform(32,task.CIFAR100.STATS) if train else transform
                super().__init__(root,train,download,fixed)
                if train:
                    del self.saved
                    with (original/"data"/"cifar-100-python"/"train").open("rb") as f:
                        block = pickle.load(f,encoding="latin1")
                    self.x = block["data"][self.ids].reshape(-1,3,32,32).transpose(0,2,3,1)
                    assert all(block["fine_labels"][idx]==y for idx,y in zip(self.ids,self.targets,strict=True))

            def __getitem__(self,i):
                if not self.train:
                    return super().__getitem__(i)
                return self.transform(Image.fromarray(self.x[i])),self.targets[i]
        task.datasets.CIFAR100 = View
        return cfg,task,runner

    class Probe(transfer.Study):
        def run(self):
            data = super().run()
            data["transform"] = plan["transforms"]
            return data

    training.init,training.Run = create,Probe


if __name__=="__main__":
    transfer.execute(here,setup)
