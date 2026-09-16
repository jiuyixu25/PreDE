#!/usr/bin/env bash
cd "${UVA_REPO:?set UVA_REPO to the unified_video_action checkout}"
export UVA_NO_VIS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PYTHON:-python}"
LOG="${LOG:-uva_heldout_eval.log}"
say(){ echo "[uvaeval $(date '+%F %T')] $*" | tee -a "$LOG"; }
run(){ local tag="$1"; shift
  say "START $tag"; i=0
  for seed in 100000 100008; do
    env "$@" timeout 7200 $PY eval_sim_seq.py -c checkpoints/libero10.ckpt \
      -o "checkpoints/ho_${tag}_q${i}" --n_test 8 --n_train 0 --test_start_seed "$seed" >>"$LOG" 2>&1
    say "  $tag batch$i rc=$?"; i=$((i+1))
  done
  say "DONE $tag"; }
say "=== UVA HELD-OUT EVAL START (predictions frozen) ==="
run u0_bf16_reference QUANT_MODE=bf16
run u5_w4_g128  QUANT_MODE=hqq_real QUANT_WBITS=4 QUANT_GROUP=128
run u7_w3_g128  QUANT_MODE=hqq_real QUANT_WBITS=3 QUANT_GROUP=128
run u6_w3_g32   QUANT_MODE=hqq_real QUANT_WBITS=3 QUANT_GROUP=32
run u8_w2_g64   QUANT_MODE=hqq_real QUANT_WBITS=2 QUANT_GROUP=64
run u4_w4_g32   QUANT_MODE=hqq_real QUANT_WBITS=4 QUANT_GROUP=32
run u3_w5_g64   QUANT_MODE=hqq_real QUANT_WBITS=5 QUANT_GROUP=64
run u2_w6_g64   QUANT_MODE=hqq_real QUANT_WBITS=6 QUANT_GROUP=64
run u1_w8_g64   QUANT_MODE=hqq_real QUANT_WBITS=8 QUANT_GROUP=64
say "=== UVA HELD-OUT EVAL DONE ==="
