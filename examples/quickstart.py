#!/usr/bin/env python3
"""Minimal end-to-end use of PreDE on a toy policy.

Replace `policy` and `rollout_successes` with your policy's action function and
closed-loop evaluation. Everything else is the procedure of the paper.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prede import calibrate, decide, label, mean_abs_component_deviation  # noqa: E402

rng = np.random.default_rng(0)
W = rng.normal(size=(16 * 7, 32))                     # a toy "policy": obs (32) -> chunk (16 x 7)


def policy(obs, weight_noise=0.0, seed=0):
    Wq = W + weight_noise * np.random.default_rng(seed).normal(size=W.shape)  # stands in for quantization
    return (Wq @ obs).reshape(16, 7)


def rollout_successes(weight_noise, n=200):
    p = 0.97 if weight_noise < 0.05 else (0.9 if weight_noise < 0.15 else 0.05)  # toy closed loop
    return round(p * n), n                             # expected counts keep the example deterministic


log = [rng.normal(size=32) for _ in range(32)]           # fixed observation log D
reference = np.stack([policy(o) for o in log])         # cached bf16 actions


def deviation(noise):
    return mean_abs_component_deviation(reference, np.stack([policy(o, noise, seed=1) for o in log]))


# 1) Calibrate once, in closed loop, on a few of the policy's own configurations.
k_ref, n_ref = rollout_successes(0.0)
development = []
for noise in (0.01, 0.03, 0.3):
    k, n = rollout_successes(noise)
    development.append((deviation(noise), label(k_ref, n_ref, k, n)))
thresholds = calibrate(development)
print("development:", [(round(d, 4), lab) for d, lab in development])
print("thresholds:", thresholds)

# 2) Predict new configurations offline, before any rollout.
for noise in (0.02, 0.1, 0.5):
    print(f"candidate noise={noise}: deviation={deviation(noise):.4f} -> {decide(deviation(noise), thresholds)}")
