"""Rebuild gpu_half/ (the exact effective fp16 weights of layers 16-31 used by pipelined prefill) from the packed
release form written by build/gh_pack.py: W_eff = diag(scale) * LUT[idx] * R, where R = blockdiag(diag(s) H_1024) / 32
is the build's online input rotation (signs s from the stored seed), attention k / v = INT8 * scale.
Runs once, on the CPU (numpy), in about a minute; runtime/serve_q9.sh calls it when HF_DIR has gh_packed/ but no gpu_half/.
    usage: gh_unpack.py <gh_packed dir> <gpu_half dir>"""
import json, os, sys, time
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

SRC, OUT = sys.argv[1:3]
BLOCK = 1024


def hadamard(n):
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


H = hadamard(BLOCK)


def rotate(w, seed):
    """w (Cout, n) -> w R: the conv weight that the build applies after rotating its input (see Hadamard in forge)."""
    n = w.shape[1]
    s = np.random.default_rng(seed).choice([-1.0, 1.0], n).astype(np.float32)
    out = np.empty_like(w)
    for b in range(n // BLOCK):
        sl = slice(b * BLOCK, (b + 1) * BLOCK)
        out[:, sl] = (w[:, sl] @ H) * (s[sl] / np.float32(32))
    return out


tmp_dir = OUT + ".partial"
os.makedirs(tmp_dir, exist_ok=True)
for f in sorted(os.listdir(SRC)):
    if not f.endswith(".safetensors"):
        continue
    t0 = time.time()
    with safe_open(f"{SRC}/{f}", "np") as h:
        T = {k: h.get_tensor(k) for k in h.keys()}
        seeds = json.loads(h.metadata()["rotation_seeds"])
    out = {}
    for k in sorted(T):
        if k.endswith(".scale"):
            base = k[:-6]
            sc = T[k].astype(np.float32)[:, None]
            if base + ".idx4" in T:
                p = T[base + ".idx4"]
                idx = np.empty((p.shape[0], p.shape[1] * 2), np.uint8)
                idx[:, 0::2], idx[:, 1::2] = p & 15, p >> 4
                w = T[base + ".lut"].astype(np.float32)[idx]
                if base in seeds:
                    w = rotate(w, seeds[base])
                out[base] = (w * sc).astype(np.float16)
            else:
                out[base] = (T[base + ".int8"].astype(np.float32) * sc).astype(np.float16)
        elif not k.endswith((".idx4", ".lut", ".int8")):
            out[k] = T[k]
    save_file(out, f"{tmp_dir}/{f}")
    print(f"{f}: {time.time() - t0:.1f}s", flush=True)
os.replace(tmp_dir, OUT) if not os.path.exists(OUT) else sys.exit(f"{OUT} exists; rebuilt copy left in {tmp_dir}")
print("UNPACK_DONE")
