# Cosmos Policy

Upstream: `nvlabs/cosmos-policy` at `18a2accadf4e7a3531e56754102af5a24d2316da`.

```bash
cd cosmos-policy
git checkout 18a2accadf4e7a3531e56754102af5a24d2316da
git apply /path/to/PreDE/adapters/cosmos_policy/patches/cosmos-policy.diff   # Franka configs, proprio noise
cp -r /path/to/PreDE/adapters/cosmos_policy/quant ./quant
cp -r /path/to/PreDE/adapters/cosmos_policy/real_franka ./real_franka      # robot only
```

## LIBERO

```bash
# closed loop: bf16 reference and a quantized configuration (four suites, 50 trials per task)
bash quant/run_eval_quant.sh 16 libero_10 50 195
QUANT_MODE=hqq_real QUANT_WBITS=3 QUANT_GROUP=64 bash quant/run_eval_quant.sh 3 libero_10 50 195
QUANT_MODE=weightonly QUANT_METHOD=rtn_perchannel bash quant/run_eval_quant.sh 4 libero_10 10 195   # held-out protocol

# offline deviation on the fixed 32-frame log (the bf16 run captures the log and reference)
QUANT_MODE=bf16 python quant/measure_deviation.py
QUANT_MODE=weightonly QUANT_WBITS=4 QUANT_METHOD=rtn_perchannel python quant/measure_deviation.py
```

`run_eval_quant.py` wraps the official `run_libero_eval` without changing its
sampling, seeds, or success detection. `QUANT_SKIP_FUTURE=1` skips the
future-image decode, which does not change the executed actions and is applied
to reference and candidate alike. The held-out protocol uses
`--num_trials_per_task 10`, seed 195, and five action-denoising steps.

RoboCasa-24 uses `quant/run_robocasa_eval_quant.py` in the RoboCasa environment
of the upstream repository with the same `QUANT_*` variables.

## Franka

`real_franka/deploy_franka.py` serves action chunks over HTTP; the quantized
and bf16 arms differ only in the weights they load:

```bash
python -m real_franka.deploy_franka --ckpt <ckpt> --data <dataset dir> --port 8777
QUANT_MODE=w4a4_svdq python -m real_franka.deploy_franka --ckpt <ckpt> --data <dataset dir> --quant w4a4
```

`GET /info` reports the median query time and peak allocated memory used in
Table III. `real_franka/measure_deviation_real.py` computes the real-log
deviation of Table II (three translational components, millimetres, 30 frames).

The robot client is not released: it depends on our lab's DROID-based robot
environment. The deployment protocol it implements is: 15 Hz execution of
16-step chunks with a new query after each chunk; third-person and wrist images
converted BGR to RGB and resized to 256x256 with area interpolation, as in the
demonstration converter; proprioception `[x, y, z, roll, pitch, yaw, gripper]`
with roll mapped to the negative branch; observations read before each step.
The fine-tunes use the configs in `patches/cosmos-policy.diff`
(`franka_cup_60demos_pnoise` for the cup task, `franka_cubesB_pnoise` for the
cubes), trained with proprioceptive noise to remove a proprioception shortcut.
