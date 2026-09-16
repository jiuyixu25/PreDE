"""PreDE: Predict Before You Deploy.

Offline prediction of quantization-induced task degradation for world action
models. The package is policy-agnostic: it takes offline action deviations and
closed-loop outcome counts and implements the labelling rule, the calibration
thresholds, the accept/reject/defer decision, scoring, and the statistics used
in the paper. Testbed-specific measurement and quantization code lives in
``adapters/``.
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
