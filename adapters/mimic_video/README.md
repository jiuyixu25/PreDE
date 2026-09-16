# mimic-video

Upstream: `mimic-video/mimic-video` at `e3355dbc93132b576c02f920a59b4fc18a4f5906`.

```bash
git apply /path/to/PreDE/adapters/mimic_video/patches/mimic-video.diff
cp mimic_quant.py precompute_t5_cache.py measure_deviation.py eval/libero/
export PREDE_QUANT_DIR=/path/to/PreDE/adapters/cosmos_policy/quant
QUANT_MODE=w4a4_svdq python eval/libero/run.py ...                  # also w8a8
QUANT_MODE=hqq_real MIMIC_NBITS=4 python eval/libero/run.py ...     # HQQ W4 (W3: MIMIC_NBITS=3)
MIMIC_CKPT_DIR=model/checkpoints python eval/libero/measure_deviation.py --quant_mode w4a4_svdq   # hqq_real: also set MIMIC_NBITS
```

The patch updates Transformer Engine imports, lets the T5 text encoder be
offloaded or replaced by a precomputed embedding cache (`MIMIC_T5_CACHE`,
written by `precompute_t5_cache.py`), calls `mimic_quant.apply_quant_from_env`
after the pipeline is built, optionally injects i.i.d. action noise
(`MIMIC_NOISE_DELTA`), and names each rollout directory after the
configuration, noise level, and seed. `MIMIC_NO_RESUME=1` disables the
upstream behaviour of skipping episodes whose videos already exist.
Quantization covers the linears of the video backbone's transformer blocks
(`QUANT_SCOPE=both` also covers the action decoder); embedders, adaLN, and final
layers stay in bf16.
