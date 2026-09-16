#!/usr/bin/env bash
# UVA PushT official protocol (n_test=50, seeds 100000-100049) in <=10-env batches.
# $1=QUANT_MODE (bf16|w8a8|w4a4_svdq) $2=tag $3=ckpt basename (pusht|pusht_multitask)
set -uo pipefail
MODE="$1"; TAG="$2"; CKPT="${3:-pusht}"
cd "${UVA_REPO:?set UVA_REPO to the unified_video_action checkout}"
PY="${PYTHON:-python}"
export UVA_NO_VIS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QUANT_MODE="$MODE"
i=0
for seed in 100000 100010 100020 100030 100040; do
  echo "[pusht-$CKPT-$TAG $(date '+%T')] batch $i: seeds $seed-$((seed+9))"
  $PY eval_pusht.py -c "checkpoints/${CKPT}.ckpt" -o "checkpoints/${CKPT}_${TAG}_q${i}" \
     --n_test 10 --n_train 0 --test_start_seed "$seed"
  echo "[pusht-$CKPT-$TAG] batch $i rc=$?"
  i=$((i+1)); sleep 5
done
echo "PUSHT_SWEEP_DONE:$CKPT:$TAG"
