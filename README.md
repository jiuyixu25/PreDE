<div align="center">

# Predict Before You Deploy

### Offline Prediction of Quantization-Induced Task Degradation for World Action Models

**Jiuyi Xu**<sup>1</sup>, **Jinjia Guo**<sup>2</sup>, **Meida Chen**<sup>3</sup>, **Jing Du**<sup>2</sup>, **Yangming Shi**<sup>1</sup>

<sup>1</sup>Colorado School of Mines &nbsp;&nbsp; <sup>2</sup>University of Florida &nbsp;&nbsp; <sup>3</sup>University of Southern California, Institute for Creative Technologies

<a href="https://arxiv.org/abs/2609.19441"><img src="https://img.shields.io/badge/arXiv-2609.19441-b31b1b.svg" alt="arXiv:2609.19441"></a>
<img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0">
<img src="https://img.shields.io/badge/python-3.9%2B-3776ab.svg" alt="Python 3.9+">

</div>

<p align="center">
  <img src="assets/robot_ladder.gif" width="100%" alt="Real-robot rollouts under three quantization configurations">
</p>

<p align="center"><em>The same Cosmos Policy fine-tunes on a Franka Research 3 under three quantization configurations, 4x speed. Low-deviation configurations (bf16, W4A4) complete the task. The high-deviation W2 configurations never reach the cup, or push the cube aside and close beside it. Counts are successes over all trials of the task.</em></p>

<p align="center">
  <img src="assets/fig1_overview.png" width="100%" alt="Overview of PreDE">
</p>

<p align="center"><em><b>Overview of PreDE.</b> (a) Closed-loop outcomes and offline action deviations of development configurations establish policy-specific acceptance and rejection thresholds. (b) New candidates are compared with cached reference actions on a fixed observation log and accepted, rejected, or deferred. (c) A separate real-robot experiment evaluates deviation groups fixed before trials.</em></p>

## Overview

World action models (WAMs) predict future observations and robot actions with
video-generation backbones, so they need substantial memory and compute at
deployment. Post-training quantization reduces memory and can accelerate
inference. However, bit width, grouping, layer coverage, and quantizer choice
define a large configuration space, and a configuration's effect on the task
only shows up in closed loop. Evaluating every candidate on a robot or in
simulation is slow and expensive.

**PreDE** (**Pre**dict Before You **De**ploy) asks a practical question:
*can we tell whether a new quantization configuration will degrade task
performance before evaluating it in closed loop?*

- **Measure offline.** PreDE replays a fixed observation log through the
  full-precision policy and the quantized candidate, and measures how far their
  actions differ.
- **Calibrate once per policy.** Two thresholds are calibrated from a few of the
  policy's own quantized configurations whose closed-loop outcomes are known.
- **Decide.** Each new candidate is accepted, rejected, or deferred. Deferral
  means the development evidence cannot settle the case, so the candidate goes to
  closed-loop evaluation.

After calibration, a decision needs only offline policy queries on the log.
There is no rollout and no robot time.

## Highlights

- **Quantization loss depends on the configuration, not only on bit width.** On
  Cosmos Policy (LIBERO), RTN W3 keeps 97.40% success with group size 128 but
  falls to 20.05% with per-channel quantization. The bf16 policy succeeds 98.38%
  of the time.
- **A deviation value means different things for different policies.** Fast-WAM
  W3 loses 5.4 points at a deviation of 0.0154. Cosmos Policy HQQ W3 loses about
  half a point at a larger deviation of 0.0179.
- **Held-out prediction.** Across 28 held-out configurations of Cosmos Policy
  and UVA, PreDE issued 21 decisions, a coverage of 75%. No issued decision was
  contradicted by the held-out closed-loop outcome. The deferred candidates
  include acceptable configurations and one with a 33-point loss.
- **Real robot.** We ran 450 trials on a Franka Research 3 with two
  independently fine-tuned Cosmos policies. Deviation groups were fixed before
  any trial. Every high-deviation configuration degraded significantly, and no
  low-deviation configuration showed a statistically significant loss.
- **Deployment benefit.** On the robot, W4A4 answers action queries 1.37x
  faster than bf16 and uses about 44% less peak GPU memory.

## Method

### Offline action deviation

The reference policy $\pi$ and the quantized policy $\pi_q$ generate action
chunks for the same $M$ logged observations, with the same inputs and random
state:

```math
\bar\delta(q;D)=\frac{1}{MHd}\sum_{i=1}^{M}\sum_{h=1}^{H}\sum_{j=1}^{d}\left|a^{q}_{ihj}-a^{\mathrm{ref}}_{ihj}\right|
```

$H$ is the chunk length and $d$ is the number of action components. Reference
actions are cached, so a new candidate needs only $M$ policy queries and no
environment interaction.

### Outcome labels

For a development configuration with observed loss
$\hat L=\hat p_0-\hat p_q$ against its matched bf16 reference:

| Label | Rule used in the paper |
|---|---|
| acceptable | $\hat L\le\epsilon_A=1$ percentage point |
| degraded | $\hat L\ge\epsilon_R=2$ points and $\hat L$ exceeds two unpooled standard errors |
| unresolved | otherwise |

A degraded label needs both a meaningful loss and evidence beyond sampling
noise. Unresolved configurations constrain nothing.

### Calibration and decision

The largest deviation among acceptable configurations and the smallest among
degraded configurations define the two thresholds:

```math
\delta_{\mathrm{acc}}=\max_{q\in C_A}\bar\delta(q;D),\qquad
\delta_{\mathrm{rej}}=\min_{q\in C_R}\bar\delta(q;D)
```

```math
g(q)=\begin{cases}
\text{accept}, & \bar\delta(q;D)\le\delta_{\mathrm{acc}}\\
\text{reject}, & \bar\delta(q;D)\ge\delta_{\mathrm{rej}}\\
\text{defer}, & \delta_{\mathrm{acc}}<\bar\delta(q;D)<\delta_{\mathrm{rej}}
\end{cases}
```

If either set is empty, or if $\delta_{\mathrm{acc}}\ge\delta_{\mathrm{rej}}$,
PreDE defers every candidate. A deferred candidate that is evaluated in closed
loop joins the development set.

### Why deviation can predict degradation

Closed-loop control can absorb small action errors, because later action
chunks are computed from the states that earlier chunks produced. Suppose the
state discrepancy between the quantized and reference rollouts contracts as
$r_{t+1}\le\rho\,r_t+K_H\epsilon$ with $0\le\rho<1$, where $\epsilon$ bounds
the action perturbation. Then the discrepancy stays below
$K_H\epsilon/(1-\rho)$. If staying within a distance $m$ of the reference
trajectory preserves success, $K_H\epsilon/(1-\rho)<m$ is enough to keep a
successful rollout successful. The margin is unknown in advance, so PreDE
calibrates it from closed-loop outcomes. The rule rests on one hypothesis:

> **Hypothesis H (single crossing within a setting).** Fix the policy, task
> distribution, control protocol, offline measurement protocol, and labeling
> rule. Then there is a threshold $\theta$ such that every acceptable
> configuration has $\bar\delta\le\theta$ and every degraded configuration has
> $\bar\delta>\theta$.

Under H, the thresholds consistent with the development labels form the
interval $[\delta_{\mathrm{acc}},\delta_{\mathrm{rej}})$. PreDE accepts or
rejects exactly where all consistent thresholds agree, and defers where they
disagree. Adding an evaluated configuration never enlarges this interval. The
paper finds no acceptable-degraded ordering contradiction within or across the
development and held-out sets of Cosmos Policy and UVA.

The thresholds belong to the setting they were calibrated in. Recalibrate when
the policy, tasks, control protocol, observation log, or labeling rule changes.

## Results

### Quantization across five world action models

Closed-loop success (%) for 33 quantized model-benchmark pairs. W8A8 uses
ViDiT-Q-based quantization, W4A4 uses SVDQuant-style quantization, and W4 and W3
use HQQ weight-only quantization. PushT and PushT-M report the target-coverage
score.

| Model | Benchmark | bf16 | W8A8 | W4A4 | W4 | W3 |
|---|---|---:|---:|---:|---:|---:|
| Cosmos-2B | LIBERO (four suites) | 98.38 | 98.12 | 97.98 | 98.20 | 97.87 |
| Cosmos-2B | RoboCasa-24 | 67.03 | 66.42 | 65.58 | 65.58 | 61.61 |
| UVA-0.5B | LIBERO-10 | 89.60 | 91.20 | 89.20 | 88.40 | 78.60 |
| UVA-0.5B | PushT | 97.47 | 99.61 | 95.79 | 96.02 | 96.79 |
| UVA-0.5B | PushT-M | 82.71 | 75.07 | 78.66 | 81.77 | 77.71 |
| mimic-2B | LIBERO-spatial | 90.40 | 91.40 | 88.30 | 92.60 | 90.20 |
| mimic-2B | LIBERO-object | 94.20 | 92.40 | 89.60 | 93.80 | 95.20 |
| RynnVLA-7B | LIBERO (four suites) | 95.30 | — | — | 95.05 | 94.75 |
| Fast-WAM-6B | LIBERO (four suites) | 95.55 | — | 95.75 | 95.55 | 90.15 |

Nineteen of the 33 entries lose at most one point relative to bf16, while
others lose several points. Neither the bit width alone nor a single deviation threshold
shared across policies explains which configurations degrade.

### Held-out prediction

<p align="center">
  <img src="assets/fig2_heldout_predictions.png" width="100%" alt="Held-out predictions and closed-loop outcomes">
</p>

<p align="center"><em>Held-out predictions and closed-loop outcomes on LIBERO-10 for (a) 20 Cosmos Policy and (b) eight UVA candidates, ordered by offline deviation within each subfigure. Cosmos thresholds are (0.02191, 0.09736) and UVA thresholds are (0.0049, 0.00925). Error bars are marginal 95% Wilson intervals for success.</em></p>

Predictions were recorded before the held-out evaluations were run.

- **Cosmos Policy.** Six development configurations over four LIBERO suites
  give $\delta_{\mathrm{acc}}=0.02191$ and $\delta_{\mathrm{rej}}=0.09736$. Of
  20 held-out candidates, PreDE accepts eight, rejects six, and defers six, a
  70% coverage. The accepted candidates reach 96 to 98 successes in 100
  episodes against a matched bf16 reference of 97/100. The rejected candidates
  reach 0/100.
- **UVA.** Four development configurations give
  $\delta_{\mathrm{acc}}=0.0049$ and $\delta_{\mathrm{rej}}=0.00925$. Each of
  eight held-out candidates runs 160 episodes. PreDE accepts five, rejects two,
  and defers one, an 87.5% coverage.
- **Deferred candidates.** The seven deferred candidates comprise three
  acceptable, one degraded, and three unresolved outcomes. Deferral marks
  configurations the development evidence cannot settle, not configurations
  that are uniformly bad.
- **Simple rules.** Two post hoc rules decide every candidate: accepting
  deviations up to a shared 0.009, or accepting weights of at least 4 bits.
  Neither falsely accepts, but they falsely reject six and five acceptable
  candidates, respectively.

### Real robot

<p align="center">
  <img src="assets/fig3_real_robot.png" width="100%" alt="Real-robot rollouts per configuration">
</p>

<p align="center"><em>One recorded episode per configuration on each task, showing contact or the corresponding attempted grasp: cup (left) and instructed blue cube (right). Low-deviation configurations (top two rows) close on the object. RTN W2 g128 pushes the cup over and closes beside the cube, RTN W2 g64 pushes the cube aside during a mis-centered descent and closes beside it, and RTN W2 pc does not approach either object.</em></p>

Two independently fine-tuned Cosmos Policy checkpoints run on a Franka Research
3. One places a paper cup on a plate, with 20 trials per configuration. The
other picks the instructed cube, with 30 trials per configuration. Before any
trial, the eight quantized configurations were split into a low-deviation and a
high-deviation group, using the gap between 1.75 and 6.32 mm for cups and
between 1.33 and 7.75 mm for cubes. The deviation is the mean over the three
translational action components on 30 logged frames.

| Configuration | Cup deviation (mm) | Cup success | Cubes deviation (mm) | Cubes success |
|---|---:|---:|---:|---:|
| bf16 | — | 19/20 | — | 25/30 |
| W8A8 | 0.14 | 19/20 | 0.12 | 26/30 |
| W4A8-pg | 0.97 | 18/20 | 0.74 | 24/30 |
| W4A4 | 1.51 | 19/20 | 1.05 | 25/30 |
| W4A8 (QServe) | 1.31 | 19/20 | 1.19 | 24/30 |
| W3 (HQQ g64) | 1.75 | 17/20 | 1.33 | 23/30 |
| W2 (RTN g64) | 6.32 | 10/20 | 7.75 | 12/30 |
| W2 (RTN g128) | 9.17 | 4/20 | 10.33 | 1/30 |
| W2 (RTN pc) | 66.10 | 0/20 | 91.60 | 0/30 |

Every high-deviation configuration degrades significantly relative to its
task's reference, with two-sided Fisher tests giving p < 0.004 for cups and
p < 0.002 for cubes. No low-deviation comparison is significant at 0.05. With
20 and 30 trials this does not establish equivalence.

### Resource profile

Measured on the RTX 5080 policy server during Franka cup-task execution. Query
latency is the median over recorded queries, and memory is peak allocated GPU
memory.

| Configuration | Query (ms) | Speedup | Memory (GB) |
|---|---:|---:|---:|
| bf16 | 2030 | 1.00x | 5.19 |
| W8A8 | 1725 | 1.18x | 3.55 |
| W4A8-pg | 2019 | 1.01x | 2.76 |
| W4A4 | 1485 | 1.37x | 2.93 |
| W4A8 (QServe) | 1772 | 1.15x | 2.73 |
| W3 (HQQ g64) | 2404 | 0.84x | 2.70 |

W4A4 gives the largest latency reduction and also lowers memory. HQQ W3 saves
the most memory but answers queries more slowly. Choosing a configuration
should weigh the predicted task outcome together with latency and memory
constraints.

<p align="center">
  <img src="assets/wallclock.gif" width="100%" alt="bf16 and W4A4 on the same cup episode in wall-clock time">
</p>

<p align="center"><em>The same cup episode in wall-clock time, 4x speed. Frame timing is reconstructed from the logged per-query latencies. W4A4 finishes in 42.7 s and bf16 in 51.0 s. Dark segments of the bar are time spent waiting for the policy, light segments are chunk execution.</em></p>

## Getting started

### Installation

```bash
git clone https://github.com/jiuyixu25/PreDE.git
cd PreDE
pip install -e .                          # the prede package and command need only NumPy
pip install -e ".[test]" && pytest        # optional: run the tests
```

### Try it

The Cosmos Policy example calibrates on the paper's development set, decides
four new candidates, and scores the decisions against their closed-loop
outcomes:

```bash
bash examples/cosmos_libero/run.sh
```

```text
acceptance threshold  delta_acc = 0.02191   (largest deviation among acceptable)
rejection threshold   delta_rej = 0.09736   (smallest deviation among degraded)
...
candidate   deviation  decision
----------  ---------  --------
RTN W4 pc      0.0194  accept
HQQ W2 g32    0.04925  defer
HQQ W2 g64    0.06955  defer
RTN W2 g64    0.17016  reject
...
2 of 4 candidates received a decision (coverage 50.0%): 2 matched, 0 contradicted, 0 with an unresolved outcome.
```

`python examples/quickstart.py` shows the same procedure with the Python API
on a toy policy.

### Use PreDE on your own policy

1. **Record a fixed observation log.** Roll out the full-precision policy, save
   the observations, and cache its action chunks with a fixed random state.
2. **Measure the deviation of each configuration.** Replay the log through the
   quantized policy with the same random state. Pass the two action arrays of
   shape `(M, H, d)` to `prede deviation`, or call
   `prede.mean_abs_component_deviation`.
3. **Evaluate a few development configurations in closed loop.** Include the
   bf16 reference, and cover both clearly harmless and clearly harmful
   configurations if you can.
4. **Calibrate.**

   ```bash
   prede calibrate development.csv -o thresholds.json
   ```

   The command prints each label and both thresholds. It also reports any
   acceptable configuration at or above a degraded one, which would break
   hypothesis H.
5. **Decide new candidates offline.**

   ```bash
   prede decide thresholds.json candidates.csv
   prede decide thresholds.json "W3 g32=0.031" "W2 g64=0.12"
   ```

6. **Close the loop on deferred candidates.** Evaluate them, add them to
   `development.csv`, and calibrate again. After a held-out evaluation,
   `prede score thresholds.json results.csv` compares the decisions with the
   observed labels.

The CSV files have a header row, and lines starting with `#` are comments:

| File | Columns |
|---|---|
| development, results | `name, deviation, successes, episodes, ref_successes, ref_episodes` (or `--reference K/N` for a shared reference) |
| candidates | `name, deviation` |

The same steps are available in Python:

```python
from prede import calibrate, decide, label, mean_abs_component_deviation

dev = mean_abs_component_deviation(reference_actions, candidate_actions)   # arrays of shape (M, H, d)

thresholds = calibrate([
    (dev_q, label(ref_successes, ref_episodes, successes_q, episodes_q))
    for dev_q, successes_q, episodes_q in development_results
])
decision = decide(dev_new, thresholds)   # "accept", "reject", or "defer"
```

Keep the observation log, action representation, included components, seeds,
and denoising steps identical for every configuration of one setting.
`prede label 97/100 92/100` labels a single configuration, and
`--eps-a`, `--eps-r`, and `--z` change the labeling rule.

### Supported world action models

[`adapters/`](adapters/README.md) contains the quantization, closed-loop
evaluation, and deviation-measurement code for the five WAMs in the paper.
Each adapter is a set of patches and scripts against a pinned upstream commit.

| Model | Size | Benchmarks | Configurations | Adapter |
|---|---|---|---|---|
| [Cosmos Policy](https://github.com/nvlabs/cosmos-policy) | 2B | LIBERO, RoboCasa-24, Franka Research 3 | W8A8, W4A8, W4A8-pg, W4A4, HQQ, RTN | [`cosmos_policy`](adapters/cosmos_policy/README.md) |
| [UVA](https://github.com/ShuangLI59/unified_video_action) | 0.5B | LIBERO-10, PushT, PushT-M | W8A8, W4A4, HQQ | [`uva`](adapters/uva/README.md) |
| [mimic-video](https://github.com/mimic-video/mimic-video) | 2B | LIBERO-spatial, LIBERO-object | W8A8, W4A4, HQQ | [`mimic_video`](adapters/mimic_video/README.md) |
| [RynnVLA-002](https://github.com/alibaba-damo-academy/WorldVLA) | 7B | LIBERO (four suites) | HQQ W4, W3 | [`rynnvla`](adapters/rynnvla/README.md) |
| [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) | 6B | LIBERO (four suites) | W4A4, HQQ W4, W3, W2 | [`fast_wam`](adapters/fast_wam/README.md) |

The [Cosmos Policy adapter](adapters/cosmos_policy/README.md) walks through
all three steps, from closed-loop evaluation to `prede decide`. Quantization
kernels (ViDiT-Q, QServe, Nunchaku, HQQ) and model checkpoints come from their
original sources.

## Repository structure

```text
PreDE/
├── prede/              core library and the `prede` command
│   ├── deviation.py    offline action deviation
│   ├── labels.py       acceptable / degraded / unresolved labels
│   ├── calibration.py  acceptance and rejection thresholds
│   ├── decision.py     accept / reject / defer, scoring
│   ├── ordering.py     label-ordering check for hypothesis H
│   ├── stats.py        Wilson, Newcombe, and Fisher statistics for reporting
│   └── cli.py          command-line interface
├── adapters/           per-model quantization, evaluation, and deviation code
├── examples/           Cosmos Policy example and a toy quickstart
├── tests/              unit tests
└── assets/             figures and GIFs
```

## Citation

The paper is on arXiv at [https://arxiv.org/abs/2609.19441](https://arxiv.org/abs/2609.19441). If you find PreDE useful, please cite:

```bibtex
@article{xu2026prede,
  title   = {Predict Before You Deploy: Offline Prediction of Quantization-Induced Task Degradation for World Action Models},
  author  = {Xu, Jiuyi and Guo, Jinjia and Chen, Meida and Du, Jing and Shi, Yangming},
  journal = {arXiv preprint arXiv:2609.19441},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.19441}
}
```

## Acknowledgements

PreDE builds on [Cosmos Policy](https://github.com/nvlabs/cosmos-policy),
[UVA](https://github.com/ShuangLI59/unified_video_action),
[mimic-video](https://github.com/mimic-video/mimic-video),
[RynnVLA-002](https://github.com/alibaba-damo-academy/WorldVLA),
[Fast-WAM](https://github.com/yuantianyuan01/FastWAM),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[RoboCasa](https://github.com/robocasa/robocasa), and PushT, and on the
quantization methods ViDiT-Q, QServe, SVDQuant (Nunchaku, DeepCompressor), and
HQQ. We thank their authors for releasing their code and models.

## License

This project is released under the [Apache License 2.0](LICENSE). The patches
in `adapters/` modify upstream projects that keep their own licenses: Cosmos
Policy, mimic-video, and WorldVLA use Apache-2.0, and UVA and Fast-WAM use MIT.
