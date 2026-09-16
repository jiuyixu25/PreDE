"""
Run the OFFICIAL RoboCasa closed-loop evaluation with quantization injected into the DiT —
without modifying the official eval script. RoboCasa twin of quant/run_eval_quant.py.

Mechanism: rebind run_robocasa_eval's module-global `get_model` to a wrapper that loads the
model then applies the env-selected quantization (see quant/quant_apply.py for QUANT_* envs).
QUANT_SKIP_FUTURE=1 additionally forces get_action onto the future-decode-free fast path
(action-identical; only safe for num_queries_best_of_n=1, i.e. no value-based selection).

Run inside the RoboCasa environment of the upstream repository (the RoboCasa and LIBERO
dependencies conflict, so it is a separate environment):
    QUANT_MODE=w4a4_svdq python quant/run_robocasa_eval_quant.py \
        --config cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference ... (official flags)
"""
import os
import sys

REPO = os.environ.get("COSMOS_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "quant"))

import cosmos_policy.experiments.robot.robocasa.run_robocasa_eval as R  # noqa: E402
from quant_apply import apply_quant_from_env  # noqa: E402

_orig_get_model = R.get_model


def _quantized_get_model(cfg):
    model, config = _orig_get_model(cfg)
    apply_quant_from_env(model)
    return model, config


R.get_model = _quantized_get_model

# Suppress per-episode MP4 saving (success rate doesn't need it).
if os.environ.get("QUANT_SAVE_VIDEOS", "0") != "1":
    R.save_rollout_video = lambda *a, **k: None
    R.save_rollout_video_with_future_image_predictions = lambda *a, **k: None

# Deployment fast-path: skip the future-image VAE decode (bit-identical actions).
if os.environ.get("QUANT_SKIP_FUTURE", "0") == "1":
    from collections import defaultdict

    _orig_get_action = R.get_action

    def _get_action_fastpath(*args, **kwargs):
        kwargs["generate_future_state_and_value_in_parallel"] = False
        rd = _orig_get_action(*args, **kwargs)
        if isinstance(rd, dict):
            rd.setdefault("future_image_predictions", defaultdict(lambda: None))
            rd.setdefault("value_prediction", 0.0)
        return rd

    R.get_action = _get_action_fastpath
    print("[QUANT] deployment fast-path: skip future-image VAE decode (action-identical, "
          "num_queries_best_of_n=1 only).", flush=True)

if __name__ == "__main__":
    print(f"[QUANT] launching official eval_robocasa with QUANT_MODE={os.environ.get('QUANT_MODE','weightonly')} "
          f"QUANT_WBITS={os.environ.get('QUANT_WBITS','16')}", flush=True)
    R.eval_robocasa()
