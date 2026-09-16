# Data

Every number in the paper is recomputed from these tables by
`scripts/reproduce_paper.py`. The tables hold recorded outcomes and offline
deviations; no raw rollout videos or model checkpoints are included.

Conventions: `deviation` is the mean absolute component action deviation of
Eq. (1) (raw action units in simulation, millimetres on the robot, three
translational components). Success counts are episodes; `pc` is per-channel
quantization, `g` the group size. Labels are not stored; they are recomputed
with `prede.label` (acceptable: loss <= 1 pp; degraded: loss >= 2 pp and more
than two unpooled standard errors; otherwise unresolved).

| File | Content |
|---|---|
| `cross_model.csv` | Table I. `in_table_summary=yes` marks the 33 quantized entries. W4 and W3 are HQQ weight-only quantization with group size 64 for every model. PushT and PushT-M report the mean target-coverage score (%) over five official batches, not a success count. Cosmos/RoboCasa W8A8 and W4 are single-seed (seed 195) and are compared with the three-seed bf16 row, as in the paper. |
| `cosmos_development.csv` | The six Cosmos development configurations (LIBERO, four suites, 50 trials per task). Labels use the three-seed bf16 reference (5903/6000). The two RTN rows are single-seed; the seed-195 bf16 reference alone is 1972/2000 (98.60%, row `bf16 (seed 195 only)` in `cross_model.csv`), against which RTN W3 g128 would lose 1.20 pp instead of 0.98 pp. |
| `cosmos_heldout.csv`, `cosmos_heldout_reference.csv` | The 20 Cosmos held-out candidates on LIBERO-10 (10 trials per task, seed 195). `batch` 1 and 2 are the two preregistered candidate lists; the four deferred batch-2 candidates received the pre-specified seed-196 replicate and are labelled with pooled counts against the pooled reference (196/200). |
| `uva_development.csv` | The four UVA development configurations (LIBERO-10, 500 episodes). |
| `uva_heldout.csv`, `uva_heldout_reference.csv` | The eight UVA held-out candidates: two batches of 80 episodes each, read from the evaluation outputs. |
| `seed_sensitivity.csv` | Cosmos deviations for four configurations under five action-generation seeds, with per-observation values (32 frames, 8 trajectories of 4 frames). |
| `robot_outcomes.csv` | Table II: 20 cup trials and 30 cube trials per configuration. `group` is the low/high assignment fixed from real-log deviation gaps before any trial. |
| `cross_policy_deviation.csv` | Deviations behind the cross-policy comparison of Fast-WAM and Cosmos Policy at three bits, with the observation log each was measured on. |
| `robot_cup_query_times.csv`, `robot_peak_memory.csv` | Table III: every recorded action-query latency of the instrumented cup episodes and the server's peak allocated memory. |

## Disclosures

* `prior_closed_loop_result` lists held-out candidates that had been evaluated
  in closed loop under another protocol before their predictions were
  recorded: Cosmos HQQ W4 g64, RTN W4 pc, HQQ W2 g64, HQQ W2 g128, and UVA
  HQQ W2 g64. None of them was used to set a threshold. The reproduction script
  reports results with and without them.
* UVA HQQ W8 g64 is recorded as 139/160 (70/80 and 69/80), the preregistered
  run. No other run of this configuration is included.
* The instrumented robot collection holds 48 episodes: two ladder rounds of
  the nine configurations on the cup task (18), one round on each of three cube
  colours (27), and three extra bf16 cup re-measurements. The first-round bf16
  and W8A8 cup episodes have no query log, so Table III uses 64 bf16, 16 W8A8,
  and 32 queries for every other configuration.
