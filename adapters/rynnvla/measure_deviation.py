#!/usr/bin/env python
"""Offline action deviation (Eq. 2 of the paper) for RynnVLA-002 7B: mean |action_q - action_bf16| on identical inputs.

Pass 1 (capture): closed-loop bf16 rollout of the first episode of the first N libero_spatial
tasks, mirroring the evaluation loop of eval_solver_libero_quant.py. The policy boundary
model.generate_action_head (model/modeling_xllmx_chameleon_ck_action_head.py:547) is
monkeypatched with a recording wrapper capturing the exact input_ids and the bf16 [H,7] action.
Pass 2 (replay): the model is quantized IN-PLACE with the identical hook the W4 closed-loop
runs used (quant_w4_util.quantize_model_w4 with RYNN_NBITS;
HQQ group_size=64 axis=1; W4 packed for tinygemm), then recorded input_ids are replayed.
Determinism: decode is greedy -- GenerationConfig(do_sample=False, max_new_tokens=1,
temperature=1, top_k=None) copied from libero_util/Chameleon_utils.py:1011-1017; the action is
read by the action head from the hidden state of prompt token 10004 (eval=True). No sampling in
either pass, model in .eval() (dropout inert), replay feeds the recorded ids verbatim.
Run with the WorldVLA environment; RYNNVLA_REPO must point at the WorldVLA checkout and
quant_w4_util.py must be in rynnvla-002/.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
import argparse
import random
import sys

REPO = os.path.join(os.environ["RYNNVLA_REPO"], "rynnvla-002")
sys.path.insert(0, REPO)                      # the launcher runs ../eval_solver_libero_quant.py from evals_libero/
os.chdir(os.path.join(REPO, "evals_libero"))  # launcher cwd; all ../ckpts relative paths resolve from here

import numpy as np
import torch
from PIL import Image
from transformers import GenerationConfig

from model import ChameleonXLLMXForConditionalGeneration_ck_action_head
from data.pre_tokenize_action_state import ItemProcessor
from libero.libero import benchmark
from libero_util.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image, quat2axisangle
from libero_util.Chameleon_utils import get_action_Chameleon_dis_awm_ck_continous_action
from quant_w4_util import quantize_model_w4

TOKENIZER = "../ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af"
# copied from Solver.unnorm_action_min_max in the evaluation script
MINV = np.array([-0.9375, -0.9375, -0.9375, -0.24214286, -0.375, -0.36428571, -1.0])
MAXV = np.array([0.9375, 0.9375, 0.9375, 0.34821429, 0.375, 0.375, 1.0])


def unnorm_action(a):
    if a.shape[0] > 7:
        a = a[:7]
    return (a + 1) / 2 * (MAXV - MINV + 1e-8) + MINV


def build_model(ckpt, time_horizon, dev):
    # mirrors Solver._model_func (eval_solver_libero_quant.py) with run_rynnvla_full.sh
    # flags: --unmask_image_logits -> mask_image_logits=False, --max_seq_len 8192,
    # --dropout 0.05 --z_loss_weight 1e-5 (both inert under .eval()); same as bench6_w4.py:22-26.
    m = ChameleonXLLMXForConditionalGeneration_ck_action_head.from_pretrained(
        ckpt, action_dim=7, time_horizon=time_horizon, max_position_embeddings=8192,
        mask_image_logits=False, dropout=0.05, z_loss_weight=1e-5,
        torch_dtype=torch.bfloat16, device_map="cpu")
    return m.to(dev).eval()


def capture_task(model, item_processor, task_suite, task_id, args, records):
    # mirrors the episode loop of eval_solver_libero_quant.py (first episode only)
    task = task_suite.get_task(task_id)
    init_states = task_suite.get_task_init_states(task_id)
    env, task_description = get_libero_env(task, resolution=args.resolution)
    env.reset()
    obs = env.set_init_state(init_states[0])
    t, n_q, done, actions_ck = 0, 0, False, []
    his_img, his_wrist_img, his_action = [], [], []
    while n_q < args.queries_per_task and not done:
        try:
            if t < 10:  # let objects settle (solver line 252)
                obs, _, done, _ = env.step(get_libero_dummy_action())
                t += 1
                continue
            img = get_libero_image(obs, args.resolution)
            wrist = get_libero_image(obs, args.resolution, "robot0_eye_in_hand_image")
            state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"]))  # solver line 273 (used unnormalized, line 277)
            cur_img, cur_wrist = Image.fromarray(img), Image.fromarray(wrist)
            if len(actions_ck) == 0:
                with torch.no_grad():
                    dis_action = get_action_Chameleon_dis_awm_ck_continous_action(
                        model, cur_img, cur_wrist, task_description, item_processor,
                        his_img, his_wrist_img, state, his_action, args.his, args.action_steps)
                for i in range(len(dis_action)):
                    actions_ck.append(dis_action[i].cpu().float().detach().numpy())
                n_q += 1
            a = actions_ck.pop(0)
            obs, _, done, _ = env.step(unnorm_action(a).tolist())
            his_img.append(cur_img)
            his_wrist_img.append(cur_wrist)
            his_action.append(a)
            t += 1
        except Exception as e:
            print(f"capture exception task {task_id} t={t}: {e}", flush=True)
            break
    try:
        env.close()
    except Exception:
        pass
    print(f">>> task {task_id} ({task_description}): {n_q} queries, done={done}, "
          f"total records {len(records)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_tasks", type=int, default=4)
    ap.add_argument("--queries_per_task", type=int, default=12)
    ap.add_argument("--task_suite_name", type=str, default="libero_spatial")
    ap.add_argument("--time_horizon", type=int, default=10)  # spatial config is *_10_256 (run_rynnvla_full.sh)
    ap.add_argument("--his", type=str, default="his_2_third_view_wrist_w_state")
    ap.add_argument("--action_steps", type=int, default=25)  # solver default; unused by continuous path
    ap.add_argument("--resolution", type=int, default=256)
    args = ap.parse_args()

    random.seed(0), np.random.seed(0), torch.manual_seed(0)  # as bench6_w4.py:19
    dev = torch.device("cuda:0")
    ckpt = f"../ckpts/RynnVLA-002/VLA_model_256/{args.task_suite_name}"

    model = build_model(ckpt, args.time_horizon, dev)
    print(f"bf16 VRAM: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    item_processor = ItemProcessor(target_size=args.resolution, tokenizer=TOKENIZER)  # solver line 164

    records = []  # list of (input_ids cpu int64 [1,L], bf16 action float cpu [H,7])
    orig_gah = model.generate_action_head  # bound method; class def at modeling_...ck_action_head.py:547

    def recording_gah(input_ids, generation_config):
        out = orig_gah(input_ids, generation_config)
        records.append((input_ids.detach().clone().cpu(), out.detach().clone().float().cpu()))
        return out

    model.generate_action_head = recording_gah  # instance attr shadows the class method

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    for task_id in range(min(args.n_tasks, task_suite.n_tasks)):
        capture_task(model, item_processor, task_suite, task_id, args, records)
    torch.save(records, f"../eval_outputs/proxy_l1_records_{args.task_suite_name}.pt")
    if not records:
        print("RYNNVLA_L1_RESULT mean=nan max=nan n=0", flush=True)
        return

    # quantize IN-PLACE: identical hook + prints as eval_solver_libero_quant.py
    print(">>> quantizing to W4 (HQQ g64 -> tinygemm int4) ...", flush=True)
    quantize_model_w4(model, nbits=int(os.environ.get("RYNN_NBITS", "4")))
    torch.cuda.empty_cache()
    print(f">>> W4 VRAM: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    # GenerationConfig copied verbatim from libero_util/Chameleon_utils.py:1011-1017 (greedy)
    gen_cfg = GenerationConfig(max_new_tokens=1, max_length=model.config.max_position_embeddings,
                               temperature=1, top_k=None, do_sample=False, eos_token_id=[8710])
    diffs = []
    refs_kept, qs_kept = [], []
    for qi, (ids, act_bf16) in enumerate(records):
        try:
            with torch.no_grad():
                act_w4 = orig_gah(ids.to(dev), gen_cfg).detach().float().cpu()
        except Exception as e:
            print(f"replay exception query {qi}: {e}", flush=True)
            continue
        d = (act_w4 - act_bf16).abs()
        diffs.append(d)
        refs_kept.append(act_bf16)
        qs_kept.append(act_w4)
        print(f"query {qi:03d}: L1 mean {d.mean().item():.6f} max {d.max().item():.6f}", flush=True)
    _dump = os.environ.get("RYNN_DUMP_NPZ", "")
    if _dump and qs_kept:
        import numpy as _np
        _np.savez(_dump, ref=torch.stack(refs_kept).numpy(), q=torch.stack(qs_kept).numpy())
        print(f"RYNNVLA_DUMP_SAVED {_dump} n={len(qs_kept)}", flush=True)
    alld = torch.cat([d.flatten() for d in diffs])
    print(f"RYNNVLA_L1_RESULT mean={alld.mean().item():.6f} max={alld.max().item():.6f} n={len(diffs)}",
          flush=True)


if __name__ == "__main__":
    main()
