"""M4 (H16) single-layer probe: build ONE layer's v8_<ctx>k entry from a stand-in export and save it as an .aimodel.

The stand-in export takes the real dense FP16 layers of the HF release's GPU half (gpu_half/layer_NN.safetensors,
layers 16-31) and quantizes them like the release graph: every matrix LUT4 with one per-tensor 16-entry LUT plus a
per-channel scale (the scale is a mul after the conv unless M4_FOLD_SCALE=1); full-attention k / v as INT8 per-channel
constants (PROBE_KV_INT8=1, default) or LUT4. The numbers are not the GPTQ export's; only the graph shape matters here
(does H16 compile it?).

    MODEL=~/Models/Qwen3.5-9B-ane-16k-research [M4_FOLD_SCALE=1] [M4_GDN4D=1] [M4_QKV_SPLIT=1] [ATT_INT8MM=...] \
      .venv/bin/python m4_probe.py <layer | lo-hi> <out.aimodel> [--ctx 8192]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MODEL", os.path.expanduser("~/Models/Qwen3.5-9B-ane-16k-research"))
os.environ.setdefault("EXPORT_DIR", os.environ["MODEL"])  # unused: layer_arrays is replaced below
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

import qwen38_coreai_build as B  # noqa: E402

GPU_HALF = Path(os.environ["MODEL"]) / "gpu_half"
KV_INT8 = os.environ.get("PROBE_KV_INT8", "1") == "1"
# PROBE_INT8_MATS=1: every big matrix INT8 per-channel (the release's INT8 layers 8-15) instead of LUT4
INT8_MATS = os.environ.get("PROBE_INT8_MATS", "0") == "1"
QUANT = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
         "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")


def lut4(w: np.ndarray):
    """Per-tensor LUT (16, 1) of the levels -8..7, per-channel scale, uint8 indices (Cout, Cin)."""
    w = w.astype(np.float32)
    s = np.maximum(np.abs(w).max(1), 1e-8) / 7.5
    idx = (np.clip(np.round(w / s[:, None]), -8, 7) + 8).astype(np.uint8)
    return np.arange(-8, 8, dtype=np.float16).reshape(16, 1), idx, s.astype(np.float16)


def int8(w: np.ndarray):
    w = w.astype(np.float32)
    s = np.maximum(np.abs(w).max(1), 1e-8) / 127
    return np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float16)


def layer_arrays(_ck, i: int) -> dict:
    t = load_file(str(GPU_HALF / f"layer_{i:02d}.safetensors"))
    if "linear_attn.conv1d.weight" in t:  # gpu_half stores (cdim, 4, 1); the builder reads the HF (cdim, 1, 4)
        t["linear_attn.conv1d.weight"] = t["linear_attn.conv1d.weight"].transpose(0, 2, 1)
    arrs = {f"{i}/{k}": t[k].astype(np.float32) for k in B.SMALL if k in t}
    for m in QUANT:
        k = f"{m}.weight"
        if k not in t:
            continue
        if INT8_MATS or (KV_INT8 and m in ("self_attn.k_proj", "self_attn.v_proj")):
            arrs[f"{i}/{k}/int8"], arrs[f"{i}/{k}/scale"] = int8(t[k])
        else:
            arrs[f"{i}/{k}/lut"], arrs[f"{i}/{k}/idx"], arrs[f"{i}/{k}/scale"] = lut4(t[k])
    if os.environ.get("PROBE_ROT", "0") == "1" and "mlp.gate_proj.weight" in t:  # the export's online MLP rotations
        arrs[f"{i}/mlp.rotation"] = np.array([1000 + i, 2000 + i], np.int64)
    return arrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layers", help="one layer (16) or a range (16-19)")
    ap.add_argument("out")
    ap.add_argument("--ctx", default="8192", help="contexts, e.g. 8192,16384")
    ap.add_argument("--rows", default="", help="entry rows, e.g. 8,16,64 (default: GDN_P); rows > GDN_P are prefill")
    a = ap.parse_args()
    B.KV_CACHE_DTYPE, B.STABLE_ATTN = "v8", True
    B.KNOWN_LUTS.clear()
    lo, _, hi = a.layers.partition("-")
    layers = list(range(int(lo), int(hi or lo) + 1))
    W = {}
    for i in layers:
        W.update(layer_arrays(None, i))
    mods = nn.ModuleList(B.LayerW(W, i) for i in layers).eval().to(torch.float16)
    del W
    entries = []
    for ctx in (int(c) for c in a.ctx.split(",")):
        for r in ([int(x) for x in a.rows.split(",")] if a.rows else [B.P]):
            e = B.Entry(mods, ctx, r, kv_cache_dtype="v8")
            entries.append((f"{'p' if r > B.P else 'v'}{r}_{ctx // 1024}k", e, e.input_names(), e.output_names()))
    flags = {k: getattr(B, k, None) for k in ("P", "GDN_CM", "QCONV_SCALE", "ATT_INT8MM")}
    print(f"probe layers {layers} ({[m.kind[0] for m in mods]}) {[x[0] for x in entries]} {flags} "
          f"kv_int8={KV_INT8} int8_mats={INT8_MATS}", flush=True)
    B.save_program(entries, Path(a.out))


if __name__ == "__main__":
    main()
