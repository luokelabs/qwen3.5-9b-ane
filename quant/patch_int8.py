"""Copy a GPTQ export (APFS clones) and re-encode chosen layers' MLP + mixer linears as INT8 per-channel (RTN of the bf16
original in the export's basis). Checks each replaced matrix against the export's own dequantized weights first.
    python patch_int8.py <src export> <dst export> <a-b>"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.linalg import hadamard

src, dst, rg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
a, b = map(int, rg.split("-")); HF = MODELS / "qwen3.5-9b"
if dst.exists():
    raise SystemExit(f"exists: {dst}")
subprocess.run(["cp", "-c", "-R", str(src), str(dst)], check=True)
ix = json.load(open(HF / "model.safetensors.index.json"))["weight_map"]
Hd = torch.tensor(hadamard(1024) / 32.0, dtype=torch.float64)


def hf(name):
    with safe_open(str(HF / ix[name]), "pt") as f:
        return f.get_tensor(name).double()


def rot(n, seed):
    """M with x_rot = x M = blockdiag(diag(signs) H) (the export's online basis); exported W = W_orig M."""
    s = torch.from_numpy(np.random.default_rng(seed).choice([-1.0, 1.0], n))
    return s, Hd


def apply_rot(w, seed):
    if seed is None:
        return w
    s, h = rot(w.shape[1], seed)
    return ((w * s).reshape(w.shape[0], -1, 1024) @ h).reshape(w.shape)


def deq(t, k):
    return t[f"{k}.lut"].float()[t[f"{k}.idx"].long()].squeeze(-1) * t[f"{k}.scale"].float()[:, None]


def int8(w):
    w = w.float(); s = w.abs().amax(1).clamp_min(1e-8) / 127.0
    return torch.clamp(torch.round(w / s[:, None]), -127, 127).to(torch.int8), s.half()


def cos(x, y):
    x, y = x.double(), y.double(); return float((x * y).sum() / (x.norm() * y.norm()))


for i in range(a, b + 1):
    P = f"model.language_model.layers.{i}."
    for fn, kind in ((f"layer_{i:02d}.safetensors", "mlp"), (f"layer_{i:02d}_mixer.safetensors", "mixer")):
        f = dst / fn
        with safe_open(str(f), "pt") as h:
            meta = dict(h.metadata() or {})
        t = load_file(str(f)); new = dict(t)
        if kind == "mlp":
            mats = {"gate": (P + "mlp.gate_proj.weight", int(meta["seed_in"])),
                    "up": (P + "mlp.up_proj.weight", int(meta["seed_in"])),
                    "down": (P + "mlp.down_proj.weight", int(meta["seed_mid"]))}
        else:
            si = int(meta["seed_in"]) if meta.get("basis") == "online" and "seed_in" in meta else None
            so = int(meta["seed_out"]) if meta.get("basis") == "online" and "seed_out" in meta else None
            mats = {}
            for k in t:
                if k.endswith(".lut"):
                    m = k[:-4]; writer = m.endswith("out_proj") or m.endswith("o_proj")
                    mats[m] = (P + m + ".weight", so if writer else si)
        for m, (name, seed) in mats.items():
            w = apply_rot(hf(name), seed)
            c = cos(w, deq(t, m))
            if c < 0.9:
                raise SystemExit(f"basis mismatch {fn} {m}: cos {c:.4f} (seed {seed})")
            q, s = int8(w)
            for suf in (".lut", ".idx", ".scale"):
                new.pop(m + suf, None)
            new[m + ".int8"], new[m + ".scale"] = q.contiguous(), s.contiguous()
            meta[f"{m}.format"] = "INT8 per-channel"
            print(f"{fn} {m}: cos(export LUT4, bf16) {c:.4f} -> INT8", flush=True)
        if kind == "mixer":
            meta["format"] = "INT8 per-channel (q9 patch: " + meta.get("format", "") + " elsewhere)"
        os.remove(f); save_file(new, str(f), metadata=meta)
print("done", dst)
