"""Choose one of two previously frozen optimizers for a paired training stream."""
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_row_dual_v276.optimizer import RowDual


def choose(params,lr,*,bounded,**kwargs):
    return (RowDual if bounded else AdaptiveMetric)(params,lr=lr,**kwargs)
