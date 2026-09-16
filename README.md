# PreDE: Predict Before You Deploy

Code and data for *Predict Before You Deploy: Offline Prediction of
Quantization-Induced Task Degradation for World Action Models*.

PreDE decides whether a new post-training quantization configuration of a
robot policy can be deployed without running it in closed loop. It replays a
fixed observation log through the full-precision policy and the candidate,
measures the mean absolute action deviation, and compares it with two
thresholds calibrated on a few of the policy's own quantized configurations:
the largest deviation among configurations with acceptable closed-loop loss and
the smallest among configurations with detected degradation. Candidates at or
below the first are accepted, at or above the second are rejected, and those in
between are deferred to closed-loop evaluation.

## Contents

| Path | What it is |
|---|---|
| `prede/` | Policy-agnostic implementation: outcome labels, calibration thresholds, decisions, scoring, label-ordering check, baselines, statistics |
| `data/` | Recorded outcomes and deviations behind every number in the paper ([data/README.md](data/README.md)) |
| `scripts/reproduce_paper.py` | Recomputes all reported numbers from `data/` |
| `scripts/make_fig_heldout.py` | Redraws the held-out prediction figure |
| `evidence/` | Preregistration records frozen during the experiments, with a hash checker ([evidence/README.md](evidence/README.md)) |
| `adapters/` | Quantization hooks, evaluation wrappers, and deviation measurement for each testbed ([adapters/README.md](adapters/README.md)) |
| `examples/quickstart.py` | End-to-end use of the API on a toy policy |
| `tests/` | Unit tests of the rule and an end-to-end reproduction test |

## Reproduce the paper's numbers

Requires Python 3.9+, NumPy, SciPy, and (for the figure) Matplotlib. No GPU.

```bash
pip install -e ".[figures,test]"
python scripts/reproduce_paper.py      # prints every table and statistic, writes results/reproduced.json
python scripts/make_fig_heldout.py     # figures/fig_heldout.pdf
python scripts/verify_evidence.py      # checks the preregistration hashes
pytest
```

## Use PreDE on your own policy

```python
from prede import label, calibrate, decide, mean_abs_component_deviation

# Offline deviation on a fixed log: actions of shape (M observations, H chunk steps, d components),
# generated with the same observations and random state for reference and candidate.
dev = mean_abs_component_deviation(reference_actions, candidate_actions)

# Calibrate once from closed-loop success counts of a few development configurations.
thresholds = calibrate([
    (dev_q, label(ref_successes, ref_episodes, q_successes, q_episodes))
    for dev_q, q_successes, q_episodes in development_results
])

decision = decide(dev_new, thresholds)   # "accept", "reject", or "defer"
```

`label` implements the paper's rule: acceptable if the observed loss is at most
1 percentage point; degraded if it is at least 2 points and exceeds two
standard errors; unresolved otherwise. Unresolved configurations set no
threshold, and missing or inverted thresholds defer every candidate. The
thresholds are specific to the policy, task distribution, control protocol,
offline measurement protocol, and labelling rule they were calibrated under.

## Testbeds

The paper evaluates Cosmos Policy, UVA, mimic-video, RynnVLA-002, and Fast-WAM
in simulation (LIBERO, RoboCasa-24, PushT) and two Cosmos Policy fine-tunes on
a Franka Research 3. `adapters/` contains the code we used for each, as patches
and add-on files against pinned upstream commits; see
[adapters/README.md](adapters/README.md) for what is included per testbed and
how to apply it. Quantization kernels (ViDiT-Q, QServe, Nunchaku,
HQQ) and model checkpoints come from their original sources and are not
redistributed.

## Citation

See `CITATION.bib`.

## License

Apache License 2.0 (`LICENSE`). The patches in `adapters/` modify upstream
projects that keep their own licenses (Cosmos Policy and mimic-video:
Apache-2.0; UVA and Fast-WAM: MIT).
