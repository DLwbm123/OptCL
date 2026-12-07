import math
import sys
from pathlib import Path

import torch
from scipy.stats import f

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nomination_v13'))
from run_pair import JointNomination, previous

N, M = 64, previous.M
F_QUANTILE = {r: float(f.ppf(1-.05/93, M, M*(N-r))) for r in (1, 2)}


class FirstGate(JointNomination):
    report = None

    def observe_first(self, step, x, e, y, w):
        phase = (step-1) % 12 + 1
        if phase <= 8 or self.coordinate is None:
            return super().observe(step, x, e, y)
        z = x @ self.basis
        self.energy += float((z @ self.coordinate).square().mean()) / 4
        self.collect(phase, z, y, e, w)
        if self.report is not None:
            self.report.pre(step, self, w)
        if phase == 12:
            return self.candidate

    def collect(self, phase, z, y, e, w):
        risk = self.validation_risk(z, e, z @ self.coordinate)
        self.mean += risk / 4
        self.squares += risk*risk / 4

    def upper(self, w):
        # squares here is the average of the four squared observations.
        return self.mean + 2*math.sqrt(max(0., self.squares-self.mean**2)/3)

    def check_write(self, w, step):
        upper = self.upper(w)
        accepted = self.energy >= .5*self.expected and upper <= .0025
        basis = self.candidate if accepted else None
        if self.report is not None:
            self.report.post(step, self, w, upper, accepted)
        self.clear()
        return basis


class Drift(FirstGate):
    def clear(self):
        super().clear()
        self.avg_response = None
        self.avg_square = 0.

    def collect(self, phase, z, y, e, w):
        super().collect(phase, z, y, e, w)
        d = self.basis @ (self.cov @ self.coordinate)
        response = w @ d
        if phase == 9:
            self.avg_response = torch.zeros_like(response)
        self.avg_response.add_(response, alpha=.25)
        self.avg_square += float(response @ response)/4

    def upper(self, w):
        response = w @ (self.basis @ (self.cov @ self.coordinate))
        drift = (float(response @ response - 2*(response @ self.avg_response)) + self.avg_square)/(2*M)
        return (math.sqrt(max(0., super().upper(w))) + math.sqrt(max(0., drift)))**2


class Response(FirstGate):
    def clear(self):
        super().clear()
        self.gram = self.cross = None
        self.y2 = 0.

    def collect(self, phase, z, y, e, w):
        if phase == 9:
            self.gram = torch.zeros_like(self.cov)
            self.cross = z.new_zeros((z.shape[1], M))
        self.gram.addmm_(z.T, z)
        self.cross.addmm_(z.T, y)
        self.y2 += float(y.square().sum())

    def upper(self, w):
        rank = self.gram.shape[0]
        if int(torch.linalg.matrix_rank(self.gram)) < rank:
            return math.inf
        p = self.candidate[:, 0]
        a = self.basis.T @ p
        fit = torch.linalg.solve(self.gram, torch.cat((self.cross, a[:, None]), dim=1))
        beta, inv_a = fit[:, :-1], fit[:, -1]
        sigma2 = max(0., self.y2-float((self.cross*beta).sum()))/(M*(N-rank))
        radius = math.sqrt(max(0., float(a @ inv_a))*M*sigma2*F_QUANTILE[rank])
        error = float(torch.linalg.vector_norm(w @ p - a @ beta))
        scale = float((self.cov @ self.coordinate).square().sum())
        return scale*(error+radius)**2/(2*M)


GATES = {'base': FirstGate, 'drift': Drift, 'response': Response}
