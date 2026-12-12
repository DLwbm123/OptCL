"""Compare active-set enumeration to an independent bounded least squares solve."""
import numpy as np
from scipy.optimize import lsq_linear
from split import box_minimum

rng = np.random.default_rng(68502)
errors = []
for i in range(200):
    x = rng.standard_normal((12, 3))
    y = rng.standard_normal((12, 3))
    if i % 5 == 0:
        x[:, -1] = x[:, 0]
        y[:, -1] = y[:, 0]
    if i % 5 == 1:
        x[:, 1] = -x[:, 0] + .001*x[:, 1]
    if i % 5 == 2:
        y *= 0
    if i % 5 == 3:
        x *= 0
    k = x.T @ x
    a, info = box_minimum(k, k+y.T @ y)
    design = np.vstack([x, y])
    rhs = np.r_[x.sum(1), np.zeros(len(y))]
    alt = lsq_linear(design, rhs, bounds=(0.,1.), method="bvls", tol=1e-12)
    value = np.sum((design@a-rhs)**2)
    assert info["loss"] <= info["base"]+1e-9
    errors.append(abs(2*alt.cost-value)/(1+rhs@rhs))
assert max(errors) < 1e-8
print("200 cases, max normalized objective difference", max(errors))
