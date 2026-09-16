#!/usr/bin/env bash
# Official LIBERO closed-loop evaluation of Cosmos Policy with a quantized DiT.
#
# Usage:
#   quant/run_eval_quant.sh [WBITS] [TASK_SUITE] [NUM_TRIALS_PER_TASK] [SEED]
# Examples:
#   quant/run_eval_quant.sh 16 libero_10 1  195                               # bf16 smoke (10 episodes)
#   QUANT_MODE=w4a4_svdq quant/run_eval_quant.sh 4 libero_10 50 195           # W4A4, 50 trials per task
#   QUANT_MODE=hqq_real QUANT_GROUP=64 quant/run_eval_quant.sh 3 libero_10 50 195
#
# QUANT_MODE selects the quantizer (default weightonly = RTN fake quantization, QUANT_METHOD
# rtn_perchannel or rtn_group); WBITS is the weight bit width (16 = bf16 reference).
# PYTHON selects the interpreter (default: python on PATH, e.g. .venv/bin/python).
# Everything else is the official evaluation code path and flags (deterministic).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
[ -f "$REPO/cosmos_env.sh" ] && source "$REPO/cosmos_env.sh"  # optional: CUDA library paths
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
cd "$REPO"

WBITS="${1:-16}"
TASK_SUITE="${2:-libero_10}"
NUM_TRIALS="${3:-50}"
SEED="${4:-195}"
export QUANT_WBITS="$WBITS"

mkdir -p "$REPO/quant/results/libero_logs"
NOTE="W${WBITS}_${TASK_SUITE}_seed${SEED}${QUANT_NOTE_SUFFIX:-}"

exec "${PYTHON:-python}" quant/run_eval_quant.py \
  --config cosmos_predict2_2b_480p_libero__inference_only \
  --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
  --config_file cosmos_policy/config/config.py \
  --use_wrist_image True \
  --use_proprio True \
  --normalize_proprio True \
  --unnormalize_actions True \
  --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
  --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
  --trained_with_image_aug True \
  --chunk_size 16 \
  --num_open_loop_steps 16 \
  --task_suite_name "$TASK_SUITE" \
  --num_trials_per_task "$NUM_TRIALS" \
  --local_log_dir quant/results/libero_logs/ \
  --randomize_seed False \
  --data_collection False \
  --available_gpus "0" \
  --seed "$SEED" \
  --use_variance_scale False \
  --deterministic True \
  --run_id_note "$NOTE" \
  --ar_future_prediction False \
  --ar_value_prediction False \
  --use_jpeg_compression True \
  --flip_images True \
  --num_denoising_steps_action "${STEPS_ACTION:-5}" \
  --num_denoising_steps_future_state 1 \
  --num_denoising_steps_value 1
