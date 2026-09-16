#!/bin/bash
# RynnVLA-002 full-suite LIBERO evaluation. Args: $1=suite $2=horizon; env W4=0|1 (quantize),
# RYNN_NBITS=4|3, TRIALS=50. RYNNVLA_REPO must point at the WorldVLA checkout.
set -uo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
unset SMOKE_TASK_ID
export SMOKE_TRIALS=${TRIALS:-50}
suite=$1; H=$2; W4=${W4:-0}
cd "${RYNNVLA_REPO:?set RYNNVLA_REPO to the WorldVLA checkout}/rynnvla-002/evals_libero"
ck=../ckpts/RynnVLA-002/VLA_model_256/$suite
[ -d "$ck" ] || { echo "SKIP $suite: no checkpoint"; exit 0; }
cfg=$(ls ../configs/$suite/his_2_third_view_wrist_w_state_${H}_256*pretokenize.yaml 2>/dev/null | grep -v nopretokenize | head -1)
[ -n "$cfg" ] || { echo "SKIP $suite: no pretokenize config"; exit 0; }
out=../eval_outputs/full_$([ "$W4" = 1 ] && echo w4 || echo bf16)_${suite}_n${SMOKE_TRIALS}
mkdir -p "$out"
echo ">>> RynnVLA $suite H=$H W4=$W4 cfg=$(basename $cfg)"
W4=$W4 torchrun --nnodes=1 --nproc_per_node=1 --master_port=$((29520+RANDOM%40)) \
    ../eval_solver_libero_quant.py --device 0 --task_suite_name $suite \
    --his his_2_third_view_wrist_w_state --half 0 --no_auto_resume \
    --resume_path $ck \
    --tokenizer_path ../ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af \
    --eval_only True --model_size 7B --batch_size 4 --accum_iter 1 --epochs 35 \
    --warmup_epochs 0.01 --lr 5e-6 --min_lr 5e-6 --wd 0.1 --clip_grad 4 \
    --action_dim 7 --time_horizon $H \
    --data_config_train $cfg --data_config_val_ind $cfg --data_config_val_ood $cfg \
    --cache_ann_on_disk --num_workers 8 --output_dir "$out" --checkpointing \
    --max_seq_len 8192 --unmask_image_logits --dropout 0.05 --z_loss_weight 1e-5 --ckpt_max_keep 0 \
    2>&1 | tee "$out"/output.log
echo "RYNNVLA_DONE $suite W4=$W4 rc=${PIPESTATUS[0]}"
