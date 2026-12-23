"""Remove a common quadratic cost without altering comparisons of equal-length steps."""
import torch
if __package__:
    from matrix_policy_history_v350.optimizer import HistoryAdam, factors
else:
    from optimizer import HistoryAdam, factors


@torch.no_grad()
def directional_factor(a):
    """Return a factor of A A^T - lambda_min(A A^T) I and the removed eigenvalue."""
    d,k=a.shape
    if k<d:
        return a,0.
    z=a.double()
    if d==1:
        return torch.zeros_like(a),float(z.square().sum())
    # Only needed if the number of retained directions spans this side.
    values,basis=torch.linalg.eigh(z@z.T)
    floor=values[0].clamp_min(0.)
    return (basis*(values-floor).clamp_min(0.).sqrt()).to(a),float(floor)


class DirectionalHistory(HistoryAdam):
    @torch.no_grad()
    def open(self,priors):
        super().open(priors)
        self.removed=[]
        if not self.stage or not priors.get(self.rule):
            return
        # Preserve self.priors for the normal unmodified history merge at stage end.
        for i,(p,(left,right)) in enumerate(zip(self.mats,priors[self.rule],strict=True)):
            a,alpha=directional_factor(left)
            b,beta=directional_factor(right)
            if a is not left or b is not right:
                self.coeffs[i]=factors(a,b,self.penalty,p)
            self.removed.append(dict(layer=i,rows=left.shape[0],cols=right.shape[0],
                  left_floor=alpha,right_floor=beta,left_mass=float(left.double().square().sum()),
                  right_mass=float(right.double().square().sum()),kept_left=float(a.double().square().sum()),
                  kept_right=float(b.double().square().sum())))

    @torch.no_grad()
    def finish(self,nupdates):
        state,detail=super().finish(nupdates)
        detail["floors"]=self.removed
        return state,detail
