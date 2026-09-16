"""PreDE: Predict Before You Deploy.

Predicts whether a post-training quantization configuration of a world action
model degrades closed-loop task success, from its offline action deviation on a
fixed observation log. The package is policy-agnostic: it takes deviations and
closed-loop success counts and implements the outcome labels, the calibration
thresholds, the accept/reject/defer decision, and scoring. The ``prede``
command exposes the same steps (see ``prede --help``). Model-specific
quantization, evaluation, and deviation measurement live in ``adapters/``.
"""
from .labels import ACCEPTABLE, DEGRADED, UNRESOLVED, label, observed_loss, two_proportion_se
from .calibration import Thresholds, calibrate, consistent_interval
from .decision import ACCEPT, REJECT, DEFER, decide, score, summarize
from .ordering import contradictions
from .deviation import mean_abs_component_deviation

__all__ = [
    "ACCEPTABLE", "DEGRADED", "UNRESOLVED", "label", "observed_loss", "two_proportion_se",
    "Thresholds", "calibrate", "consistent_interval",
    "ACCEPT", "REJECT", "DEFER", "decide", "score", "summarize",
    "contradictions", "mean_abs_component_deviation",
]
__version__ = "1.0.0"
