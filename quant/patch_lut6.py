"""Copy a GPTQ export (APFS clones) and re-encode chosen layers' MLP + mixer linears as LUT<bits> per-tensor + per-row
scale (the LUT4 export's own format, wider table): RTN-style Lloyd-Max table on w / rowmax of the bf16 original in the
export's basis. Also writes the dequantized weights back in the original basis, in qt naming, for qsens.py file:<sim>
(pass - to skip it).
L0MIX=1 also writes layer_00_mixer.safetensors: the layer-0 GatedDeltaNet in_proj_qkv / in_proj_z / out_proj, which the
GPTQ export leaves bf16, as LUT<bits> in the original basis (no rotation). The M4 build uses it (L00-03 14.5 -> 10.1 ms
per call on an M4, CMMLU-335 unchanged).
    python patch_lut6.py <src export> <dst export> <a-b> <sim.safetensors | -> [bits=6]
M4 target: L0MIX=1 python patch_lut6.py <mix128 export> <mix128 export>_l6l8_15_l0m6 8-15 -"""
import os as _os, pathlib as _pl
MODELS = _pl.Path(_os.environ.get("Q9_MODELS", "~/Models")).expanduser()
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.linalg import hadamard

src, dst, rg, sim = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
bits = int(sys.argv[5]) if len(sys.argv) > 5 else 6
K = 1 << bits
NORM = os.environ.get("NORM", "max")  # per-row scale: max (|w| max) or rms
a, b = map(int, rg.split("-")); HF = MODELS / "qwen3.5-9b"
if dst.exists():
    raise SystemExit(f"exists: {dst}")
subprocess.run(["cp", "-c", "-R", str(src), str(dst)], check=True)
ix = json.load(open(HF / "model.safetensors.index.json"))["weight_map"]
Hd = torch.tensor(hadamard(1024) / 32.0, dtype=torch.float64)


def hf(name):
    with safe_open(str(HF / ix[name]), "pt") as f:
        return f.get_tensor(name).double()


def signs(n, seed):
    return torch.from_numpy(np.random.default_rng(seed).choice([-1.0, 1.0], n))


def apply_rot(w, seed):  # exported W = W_orig M, M = blockdiag(diag(s) H)
    if seed is None:
        return w
    s = signs(w.shape[1], seed)
    return ((w * s).reshape(w.shape[0], -1, 1024) @ Hd).reshape(w.shape)


def undo_rot(w, seed):  # W_orig = W M^T: (W blocks @ H^T) * s
    if seed is None:
        return w
    s = signs(w.shape[1], seed)
    return (w.reshape(w.shape[0], -1, 1024) @ Hd.T).reshape(w.shape) * s


def deq(t, k):
    return t[f"{k}.lut"].float()[t[f"{k}.idx"].long()].squeeze(-1) * t[f"{k}.scale"].float()[:, None]


def lutq(w, iters=40, nb=16384):
    """w (R, C) -> lut (K, 1) fp16, idx (R, C) u8, scale (R,) fp16: u = w / rowmax in [-1, 1], one Lloyd-Max table."""
    w = w.float()
    s = (w.pow(2).mean(1).sqrt() if NORM == "rms" else w.abs().amax(1)).clamp_min(1e-8)
    s16 = s.half(); u = w / s16.float()[:, None]; r = float(u.abs().max()) * 1.0001
    hist = torch.histc(u, nb, -r, r).double(); ctr = torch.linspace(-r, r, nb + 1, dtype=torch.float64)
    ctr = (ctr[:-1] + ctr[1:]) / 2
    cdf = hist.cumsum(0) / hist.sum()  # quantile init, then Lloyd on the histogram
    c = ctr[torch.searchsorted(cdf, (torch.arange(K, dtype=torch.float64) + 0.5) / K).clamp(max=nb - 1)]
    for _ in range(iters):
        mid = (c[:-1] + c[1:]) / 2
        a_ = torch.bucketize(ctr, mid)
        num = torch.zeros(K, dtype=torch.float64).index_add_(0, a_, hist * ctr)
        den = torch.zeros(K, dtype=torch.float64).index_add_(0, a_, hist)
        c = torch.where(den > 0, num / den.clamp_min(1e-30), c)
        c, _ = torch.sort(c)
    c16 = c.half()
    mid = (c16[:-1].float() + c16[1:].float()) / 2
    idx = torch.bucketize(u.contiguous(), mid.contiguous())
    return c16.view(K, 1), idx.to(torch.uint8), s16


def cos(x, y):
    x, y = x.double(), y.double(); return float((x * y).sum() / (x.norm() * y.norm()))


out = {}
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
            orig = hf(name); w = apply_rot(orig, seed)
            c4 = cos(w, deq(t, m))
            if c4 < 0.9:
                raise SystemExit(f"basis mismatch {fn} {m}: cos {c4:.4f} (seed {seed})")
            lut, idx, s = lutq(w)
            new[m + ".lut"], new[m + ".idx"], new[m + ".scale"] = lut.contiguous(), idx.contiguous(), s.contiguous()
            meta[f"{m}.format"] = f"LUT{bits} per-tensor + pcs (RTN Lloyd-Max)"
            wq = lut.float()[idx.long()].squeeze(-1) * s.float()[:, None]
            back = undo_rot(wq.double(), seed)
            out[name.replace("model.language_model.", "language_model.model.")] = back.half().contiguous()
            s8 = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
            i8 = torch.clamp(torch.round(w / s8), -127, 127) * s8
            print(f"{fn} {m}: cos LUT4 {c4:.5f}  INT8 {cos(w, i8):.5f}  LUT{bits} {cos(w, wq):.5f}  back {cos(orig, back):.5f}",
                  flush=True)
        if kind == "mixer":
            meta["format"] = f"LUT{bits} per-tensor + pcs (q9 patch_lut6)"
        os.remove(f); save_file(new, str(f), metadata=meta)
if os.environ.get("L0MIX") == "1":
    f = dst / "layer_00_mixer.safetensors"
    if f.exists():
        raise SystemExit(f"exists: {f}")
    with safe_open(str(dst / "layer_01_mixer.safetensors"), "pt") as h:
        ref = h.metadata()
    new = {}; meta = {"kind": ref["kind"], "kv_format": ref["kv_format"], "format": f"LUT{bits} per-tensor + pcs (q9 l0mix)"}
    for m in ("in_proj_qkv", "in_proj_z", "out_proj"):
        name = f"model.language_model.layers.0.linear_attn.{m}.weight"; k = f"linear_attn.{m}"
        w = hf(name); lut, idx, s = lutq(w)
        new[k + ".lut"], new[k + ".idx"], new[k + ".scale"] = lut.contiguous(), idx.contiguous(), s.contiguous()
        meta[k + ".format"] = f"LUT{bits} per-tensor + pcs (RTN Lloyd-Max)"
        wq = lut.float()[idx.long()].squeeze(-1) * s.float()[:, None]
        out[name.replace("model.language_model.", "language_model.model.")] = wq.half().contiguous()
        print(f"{f.name} {k}: LUT{bits} cos {cos(w, wq):.5f}", flush=True)
    save_file(new, str(f), metadata=meta)
if sim != "-":
    save_file(out, sim)
print("done", dst, sim, len(out), "tensors")
