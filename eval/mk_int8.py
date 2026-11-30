"""INT8 per-channel (symmetric, fp16 scale per output row, RTN) fake-quant of the bf16 original's linears for chosen
layers / parts, saved in qt naming for qsens.py file:<out>.   python mk_int8.py <out.safetensors> <a-b> [mlp|mixer|all]"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, re, sys
from pathlib import Path
import mlx.core as mx
HF = MODELS / "qwen3.5-9b"
out, rg = sys.argv[1], sys.argv[2]; part = sys.argv[3] if len(sys.argv) > 3 else "all"
a, b = map(int, rg.split("-"))
ix = json.load(open(HF / "model.safetensors.index.json"))["weight_map"]
LIN = re.compile(r"^model\.language_model\.layers\.(\d+)\.(mlp\.(gate|up|down)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj)\.weight$")
res, files = {}, {}
for k, f in ix.items():
    m = LIN.match(k)
    if m and a <= int(m.group(1)) <= b and (part == "all" or (part == "mlp") == (".mlp." in k)):
        files.setdefault(f, []).append(k)
for f, ks in files.items():
    w = mx.load(str(HF / f))
    for k in ks:
        x = w[k].astype(mx.float32); s = mx.maximum(mx.abs(x).max(axis=1, keepdims=True), 1e-8) / 127.0
        q = (mx.clip(mx.round(x / s), -127, 127) * s.astype(mx.float16).astype(mx.float32)).astype(mx.float16)
        res[k.replace("model.language_model.", "language_model.model.")] = q
mx.save_safetensors(out, res); print(len(res), "tensors ->", out)
