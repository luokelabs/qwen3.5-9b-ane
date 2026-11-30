"""Reference Qwen3.5-9B MTP head (vLLM qwen3_5_mtp semantics) in torch, for acceptance studies.
h_in = target final hidden AFTER the model's final norm; e = embed(next token).
x = fc(cat(pre_fc_norm_embedding(e), pre_fc_norm_hidden(h_in))); x = full-attention decoder layer (own KV cache);
out = mtp.norm(x)  -> logits = lm_head(out); out is also the hidden for the next chained MTP step."""
import json
from pathlib import Path

import torch
from safetensors import safe_open


def rms(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def rot_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), -1)


class MTP:
    def __init__(self, model_dir, device="mps", dtype=torch.float16):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
        self.cfg, self.dev, self.dt = cfg, torch.device(device), dtype
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        want = [k for k in idx if k.startswith("mtp.")] + [
            "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"]
        W = {}
        for shard in sorted({idx[k] for k in want}):
            with safe_open(str(model_dir / shard), "pt") as f:
                for k in want:
                    if idx[k] == shard:
                        W[k] = f.get_tensor(k)
        self.emb = W["model.language_model.embed_tokens.weight"]          # stays on CPU (bf16), rows gathered
        g = lambda k: W[k].to(self.dev, self.dt)  # noqa: E731
        self.final_norm = g("model.language_model.norm.weight")
        self.lm_head = g("lm_head.weight")
        p = "mtp.layers.0."
        self.w = {k[len(p):]: g(k) for k in W if k.startswith(p)}
        self.fc = g("mtp.fc.weight")
        self.n_e, self.n_h, self.n_out = (g(f"mtp.{n}.weight") for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"))
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        rp = cfg["rope_parameters"]
        rot = int(self.hd * rp.get("partial_rotary_factor", 1.0))
        self.rot = rot
        self.inv = 1.0 / rp["rope_theta"] ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot)
        self.eps = cfg["rms_norm_eps"]
        print(f"MTP loaded: {sum(v.numel() for v in self.w.values()) / 1e6:.0f}M layer params, fc {tuple(self.fc.shape)}, "
              f"heads {self.nh}/{self.nkv}x{self.hd}, rotary {rot}", flush=True)

    def embed(self, ids):
        return self.emb[torch.as_tensor(ids)].to(self.dev, self.dt)

    def norm_target(self, y):
        """Target residual stream y (N, hidden) -> final-normed hidden (what the MTP and the head see)."""
        return rms(y.to(self.dev, self.dt), self.final_norm, self.eps)

    def logits(self, h):
        return h @ self.lm_head.T

    def cs(self, pos):
        f = torch.outer(torch.as_tensor(pos, dtype=torch.float32), self.inv)
        f = torch.cat([f, f], -1)
        return f.cos().to(self.dev, self.dt), f.sin().to(self.dev, self.dt)

    def qkv(self, x, pos):
        """x (N, hidden) already through fc. Returns q (nh, N, hd), k, v (nkv, N, hd), gate (N, nh*hd), resid."""
        w, N = self.w, x.shape[0]
        hn = rms(x, w["input_layernorm.weight"], self.eps)
        qg = (hn @ w["self_attn.q_proj.weight"].T).view(N, self.nh, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:].reshape(N, -1)
        q = rms(q, w["self_attn.q_norm.weight"], self.eps)
        k = rms((hn @ w["self_attn.k_proj.weight"].T).view(N, self.nkv, self.hd), w["self_attn.k_norm.weight"], self.eps)
        v = (hn @ w["self_attn.v_proj.weight"].T).view(N, self.nkv, self.hd)
        c, s = self.cs(pos)
        c, s = c[:, None, :], s[:, None, :]
        r = self.rot
        q = torch.cat([q[..., :r] * c + rot_half(q[..., :r]) * s, q[..., r:]], -1)
        k = torch.cat([k[..., :r] * c + rot_half(k[..., :r]) * s, k[..., r:]], -1)
        return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), gate

    def finish(self, x, attn, gate):
        """attn (nh, N, hd) -> MTP output hidden (normed, N x hidden)."""
        w, N = self.w, x.shape[0]
        a = attn.transpose(0, 1).reshape(N, -1) * torch.sigmoid(gate)
        x = x + a @ w["self_attn.o_proj.weight"].T
        hn = rms(x, w["post_attention_layernorm.weight"], self.eps)
        m = torch.nn.functional.silu(hn @ w["mlp.gate_proj.weight"].T) * (hn @ w["mlp.up_proj.weight"].T)
        x = x + m @ w["mlp.down_proj.weight"].T
        return rms(x, self.n_out, self.eps)

    def pre(self, e, h):
        return torch.cat([rms(e, self.n_e, self.eps), rms(h, self.n_h, self.eps)], -1) @ self.fc.T

    def attend(self, q, k_list, v_list, masks, chunk=1024):
        """q (nh, N, hd); k_list/v_list: key blocks (nkv, M_i, hd); masks: bool (N, M_i) True = visible.
        Query rows in chunks (bounded score memory for long sequences)."""
        if q.shape[1] > chunk:
            return torch.cat([self._attend(q[:, i:i + chunk], k_list, v_list, [m[i:i + chunk] for m in masks])
                              for i in range(0, q.shape[1], chunk)], 1)
        return self._attend(q, k_list, v_list, masks)

    def _attend(self, q, k_list, v_list, masks):
        g = self.nh // self.nkv
        sc = [((q.view(self.nkv, g, -1, self.hd) @ k.transpose(1, 2)[:, None]).float() * self.hd ** -0.5)
              .masked_fill(~m.to(q.device)[None, None], float("-inf")) for k, m in zip(k_list, masks)]
        p = torch.softmax(torch.cat(sc, -1), -1).to(self.dt)
        out, o = 0, 0
        for v, m in zip(v_list, masks):
            out = out + p[..., o:o + m.shape[1]] @ v[:, None]
            o += m.shape[1]
        return out.reshape(self.nh, -1, self.hd)


@torch.no_grad()
def chain_drafts(mtp, toks, hs, start, depth, window=None):
    """Teacher-forced step 1 over the whole sequence, then chained steps 2..depth for every position >= start - 1.
    toks: (N,) token ids; hs: (N, hidden) final-normed target hidden (hs[j] predicts toks[j+1]).
    Returns drafts (depth, N-1) with drafts[d, j] = the MTP's guess for toks[j + 2 + d] made at position j."""
    N = len(toks)
    J = torch.arange(N - 1)
    x1 = mtp.pre(mtp.embed(toks[1:]), hs[: N - 1])                     # step 1 input at position j+1
    q, k1, v1, gate = mtp.qkv(x1, (J + 1).tolist())
    causal = J[:, None] >= J[None, :]
    if window:  # sliding window over MTP positions (query j+1 vs key i+1): j - i < window
        causal = causal & ((J[:, None] - J[None, :]) < window)
    o = mtp.finish(x1, mtp.attend(q, [k1], [v1], [causal]), gate)
    d = mtp.logits(o).argmax(-1)
    drafts = [d]
    sel = J[J >= start - 1]
    ks, vs = [], []
    o, d = o[sel], d[sel]
    for step in range(2, depth + 1):
        x = mtp.pre(mtp.embed(d.cpu()), o)
        q, k, v, gate = mtp.qkv(x, (sel + step).tolist())
        ks.append(k); vs.append(v)
        vis1 = sel[:, None] >= J[None, :]
        if window:  # chained query at position sel + step, step-1 keys at J + 1
            vis1 = vis1 & ((sel[:, None] + step - (J[None, :] + 1)) < window)
        eye = torch.eye(len(sel), dtype=torch.bool)
        o = mtp.finish(x, mtp.attend(q, [k1] + ks, [v1] + vs, [vis1] + [eye] * len(ks)), gate)
        d = mtp.logits(o).argmax(-1)
        full = torch.full((N - 1,), -1, dtype=torch.long, device=d.device)
        full[sel] = d
        drafts.append(full)
    return torch.stack(drafts).cpu()


def simulate(toks, drafts, start, k):
    """Greedy spec decoding over the generated part with up to k drafts per cycle. Returns (cycles, tokens)."""
    N, p, cycles, made = len(toks), start, 0, 0
    while p < N:
        j, a = p - 1, 0
        while a < k and j + 1 + a < N - 1 + 1 and a < drafts.shape[0] and p + 1 + a < N \
                and int(drafts[a, j]) == int(toks[p + 1 + a]):
            a += 1
        step = min(a + 1, N - p)
        cycles += 1; made += step; p += step
    return cycles, made
