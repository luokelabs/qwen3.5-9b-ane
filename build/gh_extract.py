"""Exact effective dense weights of the ANE build's layers S..31 for the GPU half of the pipelined prefill.
Every quantized matrix (LUT / int8 + per-row scale + low-rank + Hadamard input rotation) is evaluated through the build's
own QConv / Hadamard modules on an identity input: W_eff = conv(rot(I)), so y = W_eff x in the original basis.
Small tensors (norms, conv1d, A_log, dt_bias, in_proj_a/b) come straight from the checkpoint.
    run from $FORGE/coreai with the q9_build.sh env; OUTD=$Q9_MODELS/qwen35-9b-ane/gpu_half S=16"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import os, sys, time
import numpy as np, torch
sys.argv = [sys.argv[0]]; sys.path.insert(0, os.getcwd())
import qwen38_coreai_build as B
from safetensors.numpy import save_file
S = int(os.environ.get("S", "16")); OUTD = os.path.expanduser(os.environ.get("OUTD", f"{MODELS}/qwen35-9b-ane/gpu_half"))
os.makedirs(OUTD, exist_ok=True)
ck = B.M.Checkpoint()
torch.set_grad_enabled(False)

def eff(conv, rot, n):
    conv = conv.float()
    I = torch.eye(n, dtype=torch.float32).reshape(1, n, n, 1).permute(0, 1, 3, 2)   # (1, n, 1, T=n): column j = e_j
    x = rot.float()(I) if rot is not None else I
    y = conv(x)                                                                      # (1, Cout, 1, n)
    return y[0, :, 0, :].numpy().astype(np.float16)                                  # W_eff (Cout, n)

for i in range(S, 32):
    t0 = time.time()
    W = B.layer_arrays(ck, i)
    L = B.LayerW(W, i)
    out, kind = {}, L.kind
    H, I_ = B.hid, B.CFG["intermediate_size"]
    out["mlp.gate_proj.weight"] = eff(L.gate, L.rin, H)
    out["mlp.up_proj.weight"] = eff(L.up, L.rin, H)
    out["mlp.down_proj.weight"] = eff(L.down, L.rmid, I_)
    out["input_layernorm.weight"] = (1 + W[f"{i}/input_layernorm.weight"]).astype(np.float16)
    out["post_attention_layernorm.weight"] = (1 + W[f"{i}/post_attention_layernorm.weight"]).astype(np.float16)
    m = L.mix
    if kind == "linear_attention":
        p = f"{i}/linear_attn."
        out["linear_attn.in_proj_qkv.weight"] = eff(m.qkv, m.rmix, H)
        out["linear_attn.in_proj_z.weight"] = eff(m.z, m.rmix, H)
        out["linear_attn.out_proj.weight"] = eff(m.out, m.rout, B.vd)
        out["linear_attn.in_proj_a.weight"] = W[p + "in_proj_a.weight"].astype(np.float16)
        out["linear_attn.in_proj_b.weight"] = W[p + "in_proj_b.weight"].astype(np.float16)
        out["linear_attn.conv1d.weight"] = np.moveaxis(W[p + "conv1d.weight"], 2, 1).astype(np.float16)   # (C, 4, 1)
        out["linear_attn.A_log"] = W[p + "A_log"].astype(np.float32)
        out["linear_attn.dt_bias"] = W[p + "dt_bias"].astype(np.float16)
        out["linear_attn.norm.weight"] = W[p + "norm.weight"].astype(np.float16)
    else:
        p = f"{i}/self_attn."
        for n_, c in (("q", m.q), ("k", m.k), ("v", m.v)):
            out[f"self_attn.{n_}_proj.weight"] = eff(c, m.rmix, H)
        out["self_attn.o_proj.weight"] = eff(m.o, m.rout, B.nh * B.hd)
        out["self_attn.q_norm.weight"] = (1 + W[p + "q_norm.weight"]).astype(np.float16)
        out["self_attn.k_norm.weight"] = (1 + W[p + "k_norm.weight"]).astype(np.float16)
    rot = {k: W[k].tolist() for k in W if k.endswith("rotation")}
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, f"{OUTD}/layer_{i:02d}.safetensors")
    print(f"layer {i} {kind} rot {rot} lr {[k for k in W if k.endswith('lr_a')]} {time.time()-t0:.0f}s", flush=True)
    del L, W, out
print("EXTRACT_DONE")
