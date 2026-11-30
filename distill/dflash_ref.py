"""DFlash (v1) drafter for Qwen3.5-9B (z-lab/Qwen3.5-9B-DFlash: 6 Qwen3 layers, block diffusion) as a torch fp32
reference with an explicit context store (all context rows kept; window per layer type).
  feats (N, 32768) = concat of target layer outputs [1, 5, ..., 29] (0-based, residual stream after the layer)
    -> fc -> hidden_norm = fused (N, 4096) -> per layer K = rope(k_norm(k_proj(fused))), V = v_proj(fused)
  block = [anchor, mask x (B-1)] target embeddings at positions p .. p+B-1, non-causal inside the block,
    attends to context rows within the layer window -> 6 layers -> norm -> target lm_head on rows 1..B-1."""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

H = Path.home()
DRAFTER = Path(os.path.expanduser(os.environ.get("DRAFTER", f"{MODELS}/qwen35-9b-dflash")))
SRC = Path(os.path.expanduser(os.environ.get("MODEL", f"{MODELS}/qwen3.5-9b")))
torch.set_grad_enabled(False)


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cos_sin(pos, dim=128, theta=10_000_000.0):
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    f = torch.as_tensor(pos, dtype=torch.float64)[:, None] * inv[None]
    ang = torch.cat([f, f], -1)
    return ang.cos().float(), ang.sin().float()


def rope(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos[:, None] + torch.cat([-x[..., h:], x[..., :h]], -1) * sin[:, None]


class Target:
    """The target's embedding (fp16 npy) and lm_head (bf16, fp32 math in row blocks)."""
    def __init__(self, head_rows=None):
        self.emb = np.load(SRC / "embed_tokens_fp16.npy", mmap_mode="r")
        wmap = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(SRC / wmap["lm_head.weight"], "pt") as f:
            self.head_w = f.get_tensor("lm_head.weight")
        self.rows = None if head_rows is None else torch.as_tensor(np.sort(head_rows))
        if self.rows is not None:
            self.head_w = self.head_w[self.rows]

    def embed(self, ids):
        return torch.from_numpy(np.asarray(self.emb[np.asarray(ids)], np.float32))

    def logits(self, h, blk=32768):
        out = torch.empty(h.shape[0], self.head_w.shape[0])
        for a in range(0, self.head_w.shape[0], blk):
            out[:, a:a + blk] = h @ self.head_w[a:a + blk].float().T
        return out

    def argmax(self, h):
        i = self.logits(h).argmax(-1)
        return i if self.rows is None else self.rows[i]


class DFlash:
    def __init__(self, path=DRAFTER):
        self.cfg = cfg = json.loads((path / "config.json").read_text())
        self.w = {}
        with safe_open(path / "model.safetensors", "pt") as f:
            for k in f.keys():
                self.w[k] = f.get_tensor(k).float()
        if os.environ.get("DEQ"):   # LUT4 export dequantized (dflash_coreai_build.py rtn_export)
            from safetensors.torch import load_file
            t = load_file(os.path.expanduser(os.environ["DEQ"]))
            for b in {k.rsplit(".", 1)[0] for k in t}:
                lut, idx, sc = t[b + ".lut"].float(), t[b + ".idx"].long(), t[b + ".scale"].float()
                self.w[b + ".weight"] = lut[idx][..., 0] * sc[:, None]
        d = cfg["dflash_config"]
        self.L, self.nh, self.nkv, self.hd = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_parameters"]["rope_theta"]
        self.win = [cfg["sliding_window"] if t == "sliding_attention" else 1 << 30 for t in cfg["layer_types"]]
        self.mask_id, self.taps = d["mask_token_id"], d["target_layer_ids"]
        self.window_override = None
        self.amax = {}

    def lin(self, x, n):
        return x @ self.w[n].T

    def context(self, feats, pos):
        """feats (N, 32768), pos (N,) -> per layer (K, V) (N, nkv, hd)."""
        self.fc_amax = float(self.lin(feats.float(), "fc.weight").abs().max()); self.feat_amax = float(feats.abs().max())
        fused = rms(self.lin(feats.float(), "fc.weight"), self.w["hidden_norm.weight"], self.eps)
        cos, sin = rope_cos_sin(pos, self.hd, self.theta)
        out = []
        for i in range(self.L):
            p = f"layers.{i}.self_attn."
            k = rms(self.lin(fused, p + "k_proj.weight").view(-1, self.nkv, self.hd), self.w[p + "k_norm.weight"], self.eps)
            out.append((rope(k, cos, sin), self.lin(fused, p + "v_proj.weight").view(-1, self.nkv, self.hd)))
        return out, fused

    def block(self, noise, p0, ctx, cpos):
        """noise (T, 4096) at positions p0.. ; ctx per layer (K, V) at positions cpos -> final-normed (T, 4096)."""
        T = noise.shape[0]
        qpos = torch.arange(p0, p0 + T)
        cos, sin = rope_cos_sin(qpos, self.hd, self.theta)
        h, g = noise.float(), self.nh // self.nkv
        cpos = torch.as_tensor(cpos)
        for i in range(self.L):
            p = f"layers.{i}."
            x = rms(h, self.w[p + "input_layernorm.weight"], self.eps)
            a = p + "self_attn."
            q = rope(rms(self.lin(x, a + "q_proj.weight").view(T, self.nh, self.hd), self.w[a + "q_norm.weight"], self.eps), cos, sin)
            kb = rope(rms(self.lin(x, a + "k_proj.weight").view(T, self.nkv, self.hd), self.w[a + "k_norm.weight"], self.eps), cos, sin)
            vb = self.lin(x, a + "v_proj.weight").view(T, self.nkv, self.hd)
            K, V = torch.cat([ctx[i][0], kb]), torch.cat([ctx[i][1], vb])
            kpos = torch.cat([cpos, qpos])
            win = self.window_override or self.win[i]
            vis = (qpos[:, None] - kpos[None]).abs() < win
            sc = torch.einsum("tkgd,skd->kgts", q.view(T, self.nkv, g, self.hd), K) * self.hd ** -0.5
            sc = sc.masked_fill(~vis[None, None], float("-inf"))
            o = torch.einsum("kgts,skd->tkgd", torch.softmax(sc, -1), V).reshape(T, -1)
            h = h + self.lin(o, a + "o_proj.weight")
            x = rms(h, self.w[p + "post_attention_layernorm.weight"], self.eps)
            m = p + "mlp."
            h = h + self.lin(torch.nn.functional.silu(self.lin(x, m + "gate_proj.weight")) * self.lin(x, m + "up_proj.weight"), m + "down_proj.weight")
            self.amax[i] = max(self.amax.get(i, 0), float(h.abs().max()))
        return rms(h, self.w["norm.weight"], self.eps)
