# Fast-WAM

Upstream: `yuantianyuan01/FastWAM` at `45d8e1458921d83f8ad6cf9ce993d371208dabd0`.

```bash
git apply /path/to/PreDE/adapters/fast_wam/patches/fastwam.diff
echo w4_hqq_w3 > .fastwam_quant          # bf16 | w4_hqq | w4_hqq_w3 | w4_hqq_w2 | w4a4_svdq
PREDE_QUANT_DIR=/path/to/PreDE/adapters/cosmos_policy/quant bash experiments/libero/run_libero_parallel_test.sh ...

# offline deviation (bf16 vs one setting)
FASTWAM_REPO=$PWD PREDE_QUANT_DIR=... python /path/to/PreDE/adapters/fast_wam/measure_deviation.py --setting W3
```

The launcher reads the configuration from `.fastwam_quant` (and optional
i.i.d. action noise from `.fastwam_noise`) in the repository root because the
evaluation panes do not inherit the caller's environment. All linears of the
DiT (`model.mot`) are quantized with HQQ at group size 64 or with W4A4 layers
(non-conforming shapes stay bf16); the 11 GB text encoder runs on the CPU with a
per-prompt embedding cache. The deviations in `data/cross_policy_deviation.csv`
were measured with `--suite libero_spatial` and the default query count.
