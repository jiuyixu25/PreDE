"""Offline action deviation (Sec. IV-A, Eq. 2 of the paper).

The statistic is the mean absolute component difference between the actions of
the quantized candidate and the cached actions of the bf16 reference, computed
on the same logged observations with matched action-generation random state:

    dev(q; D) = 1/(M H d) * sum_i sum_h sum_j |a^q_{ihj} - a^ref_{ihj}|

where M is the number of logged observations, H the action-chunk length, and d
the number of included action components. The action representation and the
included components must be identical for every configuration of one setting.
"""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np

ArrayLike = Union[np.ndarray, Sequence]


def mean_abs_component_deviation(reference: ArrayLike, candidate: ArrayLike, components=None) -> float:
    """Mean absolute component deviation between two action arrays of shape (M, H, d).

    ``components`` optionally selects the action components to include (for example
    the three translational components on the real robot).
    """
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch: reference {ref.shape} vs candidate {cand.shape}")
    if ref.ndim == 2:  # a single chunk per observation with H = 1, or (M*H, d)
        ref, cand = ref[:, None, :], cand[:, None, :]
    if ref.ndim != 3:
        raise ValueError("actions must have shape (M, H, d)")
    if components is not None:
        ref, cand = ref[..., components], cand[..., components]
    return float(np.mean(np.abs(cand - ref)))


def per_observation_deviation(reference: ArrayLike, candidate: ArrayLike, components=None) -> np.ndarray:
    """Per-observation means (length M), used for the trajectory bootstrap."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if components is not None:
        ref, cand = ref[..., components], cand[..., components]
    return np.abs(cand - ref).reshape(ref.shape[0], -1).mean(axis=1)
