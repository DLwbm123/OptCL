"""Check denominator and affine trajectory quadrature without importing GPU code."""
from pathlib import Path
import ast
import torch

source = Path(__file__).with_name("run.py")
pieces = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef)]
import torch.nn.functional as F
exec(compile(ast.Module(body=pieces, type_ignores=[]), str(source), "exec"))

torch.manual_seed(647198)
torch.set_num_threads(1)
x = torch.randn(4500, 12)
z = torch.randn_like(x)
ids = torch.arange(4500)%10
memory = Integrate()
memory.add(x.double(), z.double(), ids)
middle = (x.double()+z.double())/2
moment = (x.double().T@x.double() + 4*middle.T@middle + z.double().T@z.double())/6
print("Integrated moment error", float((moment-memory.gram).abs().max()))
assert torch.allclose(memory.gram, moment)
budget = Budget(x)
for delta in (torch.ones_like(x), z, 3*x + z):
    y = delta.double()
    coeff = torch.linalg.solve(budget.design.T @ budget.design+budget.reg*torch.eye(12).double(),
                               budget.design.T @ (y-y.mean(0)))
    cross = (y * (budget.design@coeff + y.mean(0))).sum()
    a = budget.fraction(delta)
    assert 0 <= a <= 1 and abs(a-(1-float(cross/y.square().sum()))) < 1e-10
    print("Retained fraction", a)
