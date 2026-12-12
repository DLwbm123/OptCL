from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.engine import run, BlockStep


schedule = json.loads(Path("schedule.json").read_text())


class Profile(BlockStep):
    def __init__(self, arm, model, panel):
        rules = schedule[int(model.fc.out_features>10)]
        self.rules = iter(rules)
        super().__init__(model,panel,fixed=rules[0])

    def commit(self, candidate, logits, measure, points):
        self.fixed = next(self.rules)
        return super().commit(candidate,logits,measure,points)


if __name__=="__main__":
    pairs = [(4300+i,319100+i) for i in range(1,7)]
    run(pairs,["profile"],factory=Profile)
