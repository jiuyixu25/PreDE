# Cosmos Policy

Upstream: [nvlabs/cosmos-policy](https://github.com/nvlabs/cosmos-policy) at
`18a2accadf4e7a3531e56754102af5a24d2316da`, with the LIBERO checkpoint
`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`. Set up the upstream LIBERO
environment first, then add the PreDE files:

```bash
cd cosmos-policy
git checkout 18a2accadf4e7a3531e56754102af5a24d2316da
git apply /path/to/PreDE/adapters/cosmos_policy/patches/cosmos-policy.diff   # Franka configs, proprio noise
cp -r /path/to/PreDE/adapters/cosmos_policy/quant ./quant
cp -r /path/to/PreDE/adapters/cosmos_policy/real_franka ./real_franka      # real robot only
pip install hqq                                                             # HQQ configurations
```

W8A8, W4A8, and W4A4 also need their kernels (see [../README.md](../README.md)).
RTN needs nothing extra.

## Choosing a configuration

Every script reads the configuration from the environment. The 280 linear
layers of the DiT blocks are quantized; embeddings, adaLN, and the final layer
stay in bf16.

| Configuration | Environment |
|---|---|
| bf16 reference | `QUANT_MODE=weightonly QUANT_WBITS=16` (deviation script: `QUANT_MODE=bf16`) |
| RTN W*b*, per channel | `QUANT_MODE=weightonly QUANT_WBITS=b QUANT_METHOD=rtn_perchannel` |
| RTN W*b*, group *G* | `QUANT_MODE=weightonly QUANT_WBITS=b QUANT_METHOD=rtn_group QUANT_GROUP=G` |
| HQQ W*b*, group *G* | `QUANT_MODE=hqq_real QUANT_WBITS=b QUANT_GROUP=G` |
| W8A8 (ViDiT-Q INT8) | `QUANT_MODE=w8a8` |
| W4A8 (QServe) | `QUANT_MODE=w4a8` |
| W4A8-pg (per-group) | `QUANT_MODE=w4a8_pg` |
| W4A4 (SVDQuant) | `QUANT_MODE=w4a4_svdq` |

Always set `QUANT_GROUP` for grouped configurations; the default is 128.
`run_eval_quant.sh` takes the bit width as its first argument and exports it as
`QUANT_WBITS`.

## Step 1: closed-loop outcomes of the reference and a few development configurations

```bash
# arguments: bit width, LIBERO suite, trials per task, seed
bash quant/run_eval_quant.sh 16 libero_10 50 195                                      # bf16
QUANT_MODE=w4a4_svdq bash quant/run_eval_quant.sh 4 libero_10 50 195                  # W4A4
QUANT_MODE=hqq_real QUANT_GROUP=64 bash quant/run_eval_quant.sh 3 libero_10 50 195    # HQQ W3 g64
QUANT_MODE=weightonly QUANT_METHOD=rtn_perchannel bash quant/run_eval_quant.sh 3 libero_10 50 195
```

Repeat for `libero_spatial`, `libero_object`, and `libero_goal` to cover the
four suites. The last `# episodes completed so far` and `# successes` lines
of the log in `quant/results/libero_logs/` give the counts. Set
`PYTHON=.venv/bin/python` to choose an interpreter. `run_eval_quant.py` wraps
the official `run_libero_eval` without changing its sampling, seeds, or success
detection.

## Step 2: offline deviation of every configuration

```bash
QUANT_MODE=bf16 python quant/measure_deviation.py        # once: records the 32-frame log and the reference actions
QUANT_MODE=w4a4_svdq python quant/measure_deviation.py
QUANT_MODE=hqq_real QUANT_WBITS=3 QUANT_GROUP=64 python quant/measure_deviation.py
QUANT_MODE=weightonly QUANT_WBITS=2 QUANT_METHOD=rtn_group QUANT_GROUP=32 python quant/measure_deviation.py
```

Each run appends a row to `quant/results/cosmos_deviation.csv`. The `l1_mean`
column is the deviation PreDE uses. The log holds 8 observations from each of
the four LIBERO suites, and every run replays them with the same
action-generation seed (`COSMOS_SEED`, default 195). The first command needs
the LIBERO simulator; later runs only replay the log.

## Step 3: calibrate and decide

Put the development configurations into a CSV with the columns `name,
deviation, successes, episodes, ref_successes, ref_episodes`, then run:

```bash
prede calibrate development.csv -o thresholds.json
prede decide thresholds.json "HQQ W2 g32=0.04925" "RTN W2 g64=0.17016"
```

[`examples/cosmos_libero`](../../examples/cosmos_libero) holds the development
set of the paper. Deferred candidates go back to Step 1, and their outcomes
join the development set.

The held-out protocol of the paper evaluates each candidate on LIBERO-10 with
10 trials per task, seed 195, and five action-denoising steps:

```bash
QUANT_MODE=weightonly QUANT_METHOD=rtn_perchannel bash quant/run_eval_quant.sh 4 libero_10 10 195
```

`QUANT_SKIP_FUTURE=1` skips the future-image decode. That decode does not
change the executed actions, and the flag is applied to the reference and the
candidates alike. RoboCasa-24 uses `quant/run_robocasa_eval_quant.py` in the
upstream RoboCasa environment with the same `QUANT_*` variables.

## Franka Research 3

`real_franka/deploy_franka.py` serves action chunks over HTTP. The bf16 and
quantized servers differ only in the weights they load.

```bash
python -m real_franka.deploy_franka --ckpt <ckpt> --data <dataset dir> --port 8777
QUANT_MODE=w4a4_svdq python -m real_franka.deploy_franka --ckpt <ckpt> --data <dataset dir> --quant w4a4
```

`GET /info` reports the median action-query time and the peak allocated GPU
memory. `real_franka/measure_deviation_real.py` computes the deviation on
logged robot observations. It uses the three translational components, in
millimetres, over 30 frames, and needs no robot:

```bash
QUANT_MODE=weightonly QUANT_WBITS=2 QUANT_METHOD=rtn_group QUANT_GROUP=64 \
  python real_franka/measure_deviation_real.py --task cup --tag W2-g64 --ckpt <ckpt> --data-root <dir>
```

The robot client is not included because it depends on our lab's DROID-based
robot environment. It implements the following protocol:

- Execution runs at 15 Hz with 16-step chunks, and a new query is sent after each chunk.
- Third-person and wrist images are converted from BGR to RGB and resized to 256x256 with area interpolation, as in the demonstration converter.
- Proprioception is `[x, y, z, roll, pitch, yaw, gripper]`, with roll mapped to the negative branch.
- Observations are read before each step.

The two fine-tunes use the configs in `patches/cosmos-policy.diff`.
`franka_cup_60demos_pnoise` is the cup task and `franka_cubesB_pnoise` the
cube task. Both are trained with proprioceptive noise, which removes a
proprioception shortcut.
