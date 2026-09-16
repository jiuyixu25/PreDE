# UVA

Upstream: `ShuangLI59/unified_video_action` at `e87313c3b801b43fa01acfbbe879a1a381b8bc79`
(LIBERO-10, PushT, and PushT-M checkpoints from the upstream release).

Copy the files in this directory into the repository root; `uva_quant.py`
imports the layers from `PREDE_QUANT_DIR`.

```bash
export UVA_REPO=/path/to/unified_video_action PREDE_QUANT_DIR=/path/to/PreDE/adapters/cosmos_policy/quant
# held-out protocol: 2 x 80 episodes per configuration, seeds 100000 and 100008
bash run_heldout_eval.sh
# PushT official protocol in five batches
bash run_pusht_official.sh w8a8 w8a8 pusht
# offline deviation (64 recorded queries)
QUANT_WBITS=3 QUANT_GROUP=32 python measure_deviation.py --quant_mode hqq_real
```

`eval_sim_seq.py` runs the LIBERO task runners one at a time so the evaluation
fits in 32 GB of host memory; the protocol is unchanged. Quantization applies to
the 96 transformer linears of the encoder and decoder blocks; embedders,
diffusion heads, and the CLIP text model stay in full precision.
