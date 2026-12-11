"""Run the missing v17 cell. Keep the archived prefixes and controls read-only."""
from pathlib import Path
import importlib.util
import json
import sys
from statistics import mean

import torch
from torch.nn import functional as F
from scipy.stats import t, sem

ROOT = Path.cwd()
PRIOR = ROOT.parent / 'pacs_attribution_v17'
# Deployment uses the same instrumented v17 source under a neutral filename.
source = ROOT / 'core.py'
spec = importlib.util.spec_from_file_location('core', source if source.exists() else PRIOR / 'run.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


class Audit:
    def __init__(self):
        self.states = {}
        self.orthogonality = []
        self.violations = []

    @torch.no_grad()
    def start(self, model, memory, batch):
        self.banks = []
        for bank in memory.banks:
            q = torch.stack(bank.basis, 1).double()
            gram = q.T @ q - torch.eye(q.shape[1], device=q.device, dtype=q.dtype)
            self.orthogonality.append(gram.norm().item())
            self.banks.append((q, torch.stack(bank.targets, 1).double(), torch.stack(bank.radii).double()))
        self.snapshot('checkpoint', model, memory, batch)

    def excess(self, memory):
        return [((bank.weight.detach().double() @ q - targets).norm(dim=0) - radii).clamp_min(0)
                for bank, (q, targets, radii) in zip(memory.banks, self.banks)]

    @torch.no_grad()
    def snapshot(self, name, model, memory, batch):
        assert not model.training
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(batch[0])
        self.states[name] = dict(ce=F.cross_entropy(logits.float(), batch[1]).item(),
                                 acc=100 * (logits.argmax(1) == batch[1]).sum().item() / len(batch[1]),
                                 excess=[layer.tolist() for layer in self.excess(memory)])

    def projected(self, step, model, memory, batch):
        self.violations.append(torch.stack([v.max() for v in self.excess(memory)]))
        if step == 1:
            self.snapshot('projected', model, memory, batch)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.hub.set_dir(str(core.BASE / 'cache/hub'))
    data = core.v.Images()
    rows = []
    lr = 2.5e-5
    for seed in range(316100, 316103):
        for old, new in [('photo', 'sketch'), ('sketch', 'photo')]:
            stem = f'{seed}-{old}'
            prefix = PRIOR / f'prefix-{stem}.pt'
            control = json.loads((PRIOR / f'{stem}-{lr:g}-off.json').read_text())
            metadata = json.loads((PRIOR / f'prefix-{stem}.json').read_text())
            assert (control['seed'], control['old'], control['lr'], control['mode']) == (seed, old, lr, 'off')
            audit = Audit()
            row = core.suffix(prefix, seed, (old,new), lr, 'strong', data, audit)
            assert row['switch_acc'] == control['switch_acc'] == metadata['curve'][-1]
            assert len(row['curve']) == len(control['curve']) == 15
            violations = torch.stack(audit.violations).tolist()
            core.record(f'audit-{stem}.json', dict(prefix=prefix.name, first=audit.states,
                        orthogonality=audit.orthogonality, post_max_per_bank_by_step=violations))
            rows.extend([control, row])
    result = core.paired(rows, lr, 'strong')
    per_seed = []
    for seed in range(316100, 316103):
        pairs = [r for r in result['pairs'] if r['seed'] == seed]
        per_seed.append(dict(seed=seed, **{k:mean(r[k] for r in pairs) for k in result['means']}))
    result['seed_means'] = per_seed
    result['seed_ci95'] = {}
    for k in result['means']:
        values = [r[k] for r in per_seed]
        margin = float(t.ppf(.975, 2) * sem(values))
        result['seed_ci95'][k] = [mean(values)-margin, mean(values)+margin]
    core.record('gate.json',result)
    print('development gate',result['passed'],result['means'],flush=True)


if __name__ == '__main__':
    main()
