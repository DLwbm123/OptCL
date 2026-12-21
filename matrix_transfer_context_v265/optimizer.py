"""Use the same group support test before adjusting curvature with historical mass."""
from pathlib import Path
import sys
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_context_v262.optimizer import Context
from matrix_competition_v257.optimizer import CompetitionMetric


class AdaptiveMetric(Context,CompetitionMetric):
    """Group evidence selects eligibility, accumulated mass changes dual curvature."""
