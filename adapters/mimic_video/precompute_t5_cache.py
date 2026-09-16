"""Precompute T5 embeddings for a LIBERO suite's task descriptions (one-time, T5-only on GPU).

Saves {task_description: embedding_tensor(cpu)} to --out. run.py (patched) loads this via
MIMIC_T5_CACHE and passes prompt_embedding=..., so the 22GB T5 never coexists with the models.
Mirrors cosmos-policy's precomputed-T5-pkl design.
"""
import argparse
import torch
from libero.libero import benchmark
from cosmos_predict2.configs.config import make_config
from imaginaire.utils.config_helper import override
from imaginaire.auxiliary.text_encoder import CosmosT5TextEncoder

p = argparse.ArgumentParser()
p.add_argument("--experiment", required=True)
p.add_argument("--suite", default="libero_spatial")
p.add_argument("--out", required=True)
a = p.parse_args()

config = make_config()
config = override(config, ["--", f"experiment={a.experiment}"])
enc = CosmosT5TextEncoder(config=config.model.config.video_pipe_config.text_encoder.t5,
                          device="cuda", torch_dtype=torch.bfloat16)

suite = benchmark.get_benchmark_dict()[a.suite]()
cache = {}
for i in range(suite.n_tasks):
    desc = suite.get_task(i).language.replace("black bowl", "bowl")  # same normalization as run.py
    with torch.no_grad():
        emb = enc.encode_prompts([desc], max_length=512)
    cache[desc] = emb.cpu()
    print(f"[{i}] {desc[:60]}  emb {tuple(emb.shape)}")
torch.save(cache, a.out)
print("saved", a.out, len(cache), "entries")
