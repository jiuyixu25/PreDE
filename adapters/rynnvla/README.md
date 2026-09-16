# RynnVLA-002

Upstream: `alibaba-damo-academy/WorldVLA` at `e548ccc2977ba4fc06013de18192fa6245e454a4`
(RynnVLA-002 lives in `rynnvla-002/`), with the RynnVLA-002 LIBERO checkpoints
and the Lumina-mGPT-7B tokenizer from the upstream instructions.

```bash
export RYNNVLA_REPO=/path/to/WorldVLA
cd $RYNNVLA_REPO/rynnvla-002
cp eval_solver_libero_continous_w_state.py eval_solver_libero_quant.py
patch eval_solver_libero_quant.py < /path/to/PreDE/adapters/rynnvla/patches/eval_solver_libero_quant.diff
cp /path/to/PreDE/adapters/rynnvla/quant_w4_util.py .

# closed loop, 50 trials per task (horizon 10 for LIBERO-spatial and LIBERO-10, 5 for object and goal)
W4=0 bash /path/to/PreDE/adapters/rynnvla/run_rynnvla_full.sh libero_spatial 10              # bf16
W4=1 RYNN_NBITS=4 bash /path/to/PreDE/adapters/rynnvla/run_rynnvla_full.sh libero_spatial 10 # W4
W4=1 RYNN_NBITS=3 bash /path/to/PreDE/adapters/rynnvla/run_rynnvla_full.sh libero_spatial 10 # W3

# offline deviation
RYNN_NBITS=3 python /path/to/PreDE/adapters/rynnvla/measure_deviation.py
```

The patch evaluates all tasks of a suite (or one task with `SMOKE_TASK_ID`),
quantizes the 224 backbone linears and the LM head with HQQ at group size 64
when `W4=1` (W4 packed for the tinygemm INT4 kernel; other bit widths use the
PyTorch HQQ backend), and optionally injects i.i.d. action noise
(`RYNN_NOISE_DELTA`). The action head and embeddings stay in bf16. The
backbone is autoregressive and has no activation-quantization path, so there is
no W8A8 or W4A4 entry.
