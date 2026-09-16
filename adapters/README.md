# Testbed adapters

Code to quantize each world action model, evaluate it in closed loop, and
measure its offline action deviation. Each adapter patches or extends an
upstream repository, which we do not redistribute. Each directory names the
upstream commit and explains how to apply the changes.

Every testbed follows the same three steps:

1. **Closed loop, once per policy.** Evaluate the bf16 reference and a few
   development configurations, and record successes and episodes.
2. **Offline, for every configuration.** Run the testbed's
   `measure_deviation.py`, which replays a fixed observation log through the
   reference and the quantized policy with the same random state. The script
   prints the mean deviation (`*_L1_RESULT ... mean=`), and Cosmos Policy also
   writes it to a CSV. With a dump option set (`--dump_npz`, `UVA_DUMP_NPZ`, or
   `RYNN_DUMP_NPZ`), the action chunks are saved and `prede deviation dump.npz`
   recomputes the value.
3. **Decide.** Run `prede calibrate` on the development set, then
   `prede decide` on new candidates (see the [main README](../README.md)).

The files are the code used for the paper, with machine-specific paths
replaced by environment variables. For this release, the patches were checked
to apply to the stated commits and every Python file was checked to compile.

| Testbed | Upstream (commit) | Included |
|---|---|---|
| Cosmos Policy | [nvlabs/cosmos-policy](https://github.com/nvlabs/cosmos-policy) (`18a2acc`) | quantized linear layers, LIBERO and RoboCasa evaluation wrappers, deviation measurement, Franka fine-tune configs, Franka policy server, real-log deviation |
| UVA | [ShuangLI59/unified_video_action](https://github.com/ShuangLI59/unified_video_action) (`e87313c`) | quantization hook, sequential LIBERO and PushT evaluation, deviation measurement, held-out launcher |
| mimic-video | [mimic-video/mimic-video](https://github.com/mimic-video/mimic-video) (`e3355db`) | quantization hook (W8A8, W4A4, HQQ), evaluation patch, T5 embedding cache, deviation measurement |
| RynnVLA-002 | [alibaba-damo-academy/WorldVLA](https://github.com/alibaba-damo-academy/WorldVLA) (`e548ccc`) | HQQ W4/W3 utility, evaluation patch and launcher, deviation measurement |
| Fast-WAM | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) (`45d8e14`) | evaluation patch (HQQ W4/W3/W2, W4A4, text-encoder offload), quantization module, deviation measurement |

The robot client is not included (see `cosmos_policy/README.md`).

## Quantized layers and kernels

`cosmos_policy/quant/` holds the layer implementations shared by all testbeds.
The other adapters import them from `PREDE_QUANT_DIR`, so set it to the
absolute path of `adapters/cosmos_policy/quant` in your PreDE checkout:

```bash
export PREDE_QUANT_DIR=/path/to/PreDE/adapters/cosmos_policy/quant
```

Kernels are not redistributed:

| Configuration | Layer | Kernel dependency |
|---|---|---|
| W8A8 | `int8_viditq_linear.py` | ViDiT-Q `kernels/` (`viditq_extension`), built for the target GPU |
| W4A8 (QServe) | `int4a8_viditq_linear.py` | same |
| W4A8-pg | `int4a8_pergroup_viditq_linear.py` | QServe/omniserve `kernels/csrc/qgemm/w4a8_per_group`, built as `qgemm_w4a8_per_group`; point `QSERVE_W4A8_PG_BUILD` at the build directory |
| W4A4 | `int4a4_svdq_linear.py` | Nunchaku (SVDQuant) and DeepCompressor's weight packer; point `DEEPCOMPRESSOR_DIR` at a DeepCompressor checkout |
| HQQ W4/W3/W2 | `quant_apply.py` (`hqq_real`) | `hqq` (PyTorch backend) |
| RTN W8–W2 | `fakequant.py` (`weightonly`) | none; fake quantization with bf16 storage |

ViDiT-Q's `kernels/setup.py` only lists compute capabilities up to 9.0; building
for RTX 50-series GPUs requires adding `12.0` and parsing two-digit major
versions.

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `QUANT_MODE` | all | `bf16`, `w8a8`, `w4a8`, `w4a8_pg`, `w4a4_svdq`, `hqq_real`, `weightonly` |
| `QUANT_WBITS`, `QUANT_GROUP`, `QUANT_METHOD` | `hqq_real`, `weightonly` | bit width, group size, `rtn_group` / `rtn_perchannel` |
| `QUANT_DRAW_SEED` | Cosmos | fixes the random state used while constructing quantizers |
| `QUANT_NOISE_DELTA` | Cosmos | injects i.i.d. Gaussian action noise with mean absolute value equal to this number |
| `COSMOS_REPO`, `UVA_REPO` | Cosmos, UVA | repository root (default: parent of the script) |
| `PREDE_QUANT_DIR` | UVA, mimic-video, Fast-WAM | directory with the quantized layer implementations |
| `MIMIC_NBITS`, `RYNN_NBITS` | mimic-video, RynnVLA | HQQ bit width (`QUANT_MODE=hqq_real` for mimic-video, `W4=1` for RynnVLA) |
| `MIMIC_NOISE_DELTA`, `RYNN_NOISE_DELTA`, `.fastwam_noise` | mimic-video, RynnVLA, Fast-WAM | i.i.d. action-noise magnitude, as `QUANT_NOISE_DELTA` |
