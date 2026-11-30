"""Build an mlx-lm model dir of the ANE build (fp16, already in mlx-lm form: norms 1+w, conv1d (C,4,1)) from a pack
dir + the original HF dir (config, tokenizer, embed_tokens).   python qt_unpack.py <pack dir> <hf dir> <out dir>"""
import os, sys, json, shutil, glob
import numpy as np
import mlx.core as mx
from safetensors.numpy import load_file, save_file
pk, hf, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
def unpack(f):
    w, o = load_file(f), {}
    for k, v in w.items():
        if k.endswith(".s"):
            continue
        if k.endswith(".q"):
            o[k[:-2]] = (v.astype(np.float32) * w[k[:-2] + ".s"].astype(np.float32)).astype(np.float16)
        else:
            o[k] = v
    return o
idx = {}
for i in range(32):
    w = {f"language_model.model.layers.{i}.{k}": v for k, v in unpack(f"{pk}/layer_{i:02d}.safetensors").items()}
    fn = f"model-{i:02d}.safetensors"; save_file(w, f"{out}/{fn}"); idx.update({k: fn for k in w})
h = unpack(f"{pk}/head.safetensors")
# embed: the original HF bf16 embedding -> fp16 (what the ANE build embeds with)
ix = json.load(open(f"{hf}/model.safetensors.index.json"))["weight_map"]
ek = [k for k in ix if k.endswith("embed_tokens.weight") and "mtp" not in k][0]
emb = mx.load(f"{hf}/{ix[ek]}")[ek].astype(mx.float16)
w = {"language_model.lm_head.weight": h["lm_head.weight"], "language_model.model.norm.weight": h["norm.weight"]}
fn = "model-head.safetensors"; save_file(w, f"{out}/{fn}"); idx.update({k: fn for k in w})
mx.save_safetensors(f"{out}/model-embed.safetensors", {"language_model.model.embed_tokens.weight": emb})
idx["language_model.model.embed_tokens.weight"] = "model-embed.safetensors"
json.dump({"metadata": {}, "weight_map": idx}, open(f"{out}/model.safetensors.index.json", "w"))
for f in glob.glob(f"{hf}/*.json") + glob.glob(f"{hf}/*.jinja") + glob.glob(f"{hf}/*.txt"):
    if not f.endswith("model.safetensors.index.json"):
        shutil.copy(f, out)
print("UNPACK_DONE", out)
