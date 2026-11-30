"""Core AI build of the Qwen3.5-9B DFlash (v1) drafter (z-lab/Qwen3.5-9B-DFlash, 6 Qwen3 layers) for the ANE, after
forge-9b coreai/dflash2_coreai_build.py (same fp16 tricks: max-normalized RMSNorm, residual carried / RESID_SCALE from
layer 0's attention add, LUT refold LUT_F, host feature scale FEAT_SCALE; host-owned ring kc<i> / vc<i> as inputs, the
call returns the K / V of its new context rows), without DFlash2's dynamic convs and selector. Draft head = the
top-HEAD_N rows (vocab_rank.npy) of the target's LUT4 lm_head, logits (T - 1, HEAD_N) of rows 1..T-1.
Entries: draft (R = 8 new context rows + block [anchor, mask x 7]) and ctx64 (64 context rows -> K / V).
    env: DRAFTER, MODEL (target HF dir: embeddings), EXPORT_DIR (target GPTQ export: lm_head), OUT, HEAD_N, VOCAB_RANK,
         RESID_SCALE, W"""
from __future__ import annotations
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file, load_file

E = os.path.expanduser
FORGE = Path(E(os.environ.get("FORGE", "~/forge-9b")))
sys.path.insert(0, str(FORGE / "coreai")); sys.path.insert(0, str(FORGE / "scripts"))
import qwen38_coreai_build as B  # noqa: E402
import qwen3_lut_common as LC  # noqa: E402

DRAFTER = Path(E(os.environ.get("DRAFTER", f"{MODELS}/qwen35-9b-dflash")))
MODEL = Path(E(os.environ.get("MODEL", f"{MODELS}/qwen3.5-9b")))
TARGET_EXPORT = Path(E(os.environ.get("EXPORT_DIR", f"{WORK}/gptq/export/q9_lut4_gptq_aw_asym_mix128")))
QEXP = Path(E(os.environ.get("DFLASH_EXPORT", f"{WORK}/dflash_export")))
OUT = Path(E(os.environ.get("OUT", f"{MODELS}/qwen35-9b-ane/dflash")))
HEAD_N = int(os.environ.get("HEAD_N", "32768"))
VOCAB_RANK = E(os.environ.get("VOCAB_RANK", f"{WORK}/vocab_rank.npy"))
HEAD_PART = 31040
W, T, R, RP = int(os.environ.get("W", "2048")), int(os.environ.get("DT", "8")), int(os.environ.get("DT", "8")), 64  # q9 patch: DT=16 -> 15 drafts
RESID_SCALE = float(os.environ.get("RESID_SCALE", "256"))
LUT_F = {"down": 1 / 64, "default": 1 / 16}
FEAT_SCALE = float(os.environ.get("FEAT_SCALE", "0.125"))
TAG = os.environ.get("TAG", "")
FC_SPLIT = int(os.environ.get("FC_SPLIT", "2"))
NL = int(os.environ.get("NL", "0"))           # bisect: only the first NL layers in the draft entry
NO_HEAD = os.environ.get("NO_HEAD") == "1"   # bisect: logits = the normed hidden rows (no head)
f16 = torch.float16
torch.set_grad_enabled(False)
cfg = json.loads((DRAFTER / "config.json").read_text())
HID, NH, NKV, HD, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"]
NF = HID * len(cfg["dflash_config"]["target_layer_ids"])
BIG = ["fc"] + [f"layers.{i}.{m}" for i in range(L) for m in
                ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]


def rtn_export():
    """LUT4 per-tensor + pcs, round to nearest (cached)."""
    f = QEXP / "drafter_lut4.safetensors"
    if f.exists():
        return load_file(str(f))
    spec = LC.FORMATS["LUT4 per-tensor + pcs"][1]
    t, t0 = {}, time.time()
    with safe_open(DRAFTER / "model.safetensors", "pt") as sf:
        for n in BIG:
            w = sf.get_tensor(n + ".weight").float()
            rnd = LC.make_rounder(w, spec, device=torch.device("cpu"), seed=0)
            q = rnd(w)
            lut, idx, sc = LC.encode(rnd, q)
            t[f"{n}.lut"], t[f"{n}.idx"], t[f"{n}.scale"] = lut.contiguous(), idx.contiguous(), sc.contiguous()
            snr = float(10 * torch.log10(w.pow(2).sum() / (w - q).pow(2).sum()))
            print(f"  {n}: SNR {snr:.1f} dB", flush=True)
    QEXP.mkdir(parents=True, exist_ok=True)
    save_file(t, str(f), metadata={"format": "LUT4 per-tensor + pcs", "method": "rtn"})
    print(f"RTN export {f} ({time.time() - t0:.0f}s)", flush=True)
    return t




def qdict(t):
    w = {}
    for n in BIG:
        lut, idx, sc = t[f"{n}.lut"].numpy().astype(np.float32), t[f"{n}.idx"].numpy(), t[f"{n}.scale"].numpy().astype(np.float32)
        if n.endswith(("o_proj", "down_proj")):
            sc = sc / RESID_SCALE
        fold = LUT_F["down" if n.endswith("down_proj") else "default"]
        w[f"{n}/lut"], w[f"{n}/idx"], w[f"{n}/scale"] = (lut * fold).astype(np.float16), idx.astype(np.uint8), (sc / fold).astype(np.float16)
    with safe_open(DRAFTER / "model.safetensors", "pt") as sf:
        for k in sf.keys():
            if k.endswith("norm.weight"):
                w[k] = sf.get_tensor(k).float().numpy()
    return w


def rms_robust(x, w, dim, eps=1e-6):
    m = x.abs().amax(dim, keepdim=True).clamp_min(1e-3)
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(dim, keepdim=True) + eps / (m * m)) * w


def rope(t, cos, sin):
    h = t.shape[-1] // 2
    return t * cos + torch.cat([-t[..., h:], t[..., :h]], -1) * sin


def heads(x, n, rows):
    return x.reshape(n, HD, rows).permute(0, 2, 1)


def qc(w, name):
    return B.QConv({k.replace(name + "/", "x/"): v for k, v in w.items() if k.startswith(name + "/")}, "x")


class Layer(nn.Module):
    def __init__(self, w, i):
        super().__init__()
        p = f"layers.{i}."
        self.i = i
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, n, qc(w, p + "self_attn." + n))
        for n in ("gate_proj", "up_proj", "down_proj"):
            setattr(self, n, qc(w, p + "mlp." + n))
        b = lambda k, *s: torch.from_numpy(w[p + k].astype(np.float16)).reshape(*s)  # noqa: E731
        self.register_buffer("in_ln", b("input_layernorm.weight", 1, -1, 1, 1))
        self.register_buffer("post_ln", b("post_attention_layernorm.weight", 1, -1, 1, 1))
        self.register_buffer("q_norm", b("self_attn.q_norm.weight", -1))
        self.register_buffer("k_norm", b("self_attn.k_norm.weight", -1))

    def ctx_kv(self, fused, cos, sin, rows):
        k = rope(rms_robust(heads(self.k_proj(fused), NKV, rows), self.k_norm, -1), cos, sin)
        return k, heads(self.v_proj(fused), NKV, rows)

    def forward(self, x, kc, vc, kx, vx, q_cos, q_sin, mask):
        grp, T = NH // NKV, x.shape[3]   # q9 patch: rows of this entry (draft T or draft8)
        n = rms_robust(x, self.in_ln, 1)
        q = rope(rms_robust(heads(self.q_proj(n), NH, T), self.q_norm, -1), q_cos, q_sin)
        kb = rope(rms_robust(heads(self.k_proj(n), NKV, T), self.k_norm, -1), q_cos, q_sin)
        vb = heads(self.v_proj(n), NKV, T)
        qg = q.reshape(NKV, grp * T, HD)
        nr = kx.shape[1]
        s = torch.cat([qg @ kc.transpose(1, 2), qg @ kx.transpose(1, 2), qg @ kb.transpose(1, 2)], 2) * HD ** -0.5
        s = s.reshape(NKV, grp, T, W + nr + T) + mask
        pr = torch.softmax(s, -1).reshape(NKV, grp * T, W + nr + T)
        o = pr[..., :W] @ vc + pr[..., W:W + nr] @ vx + pr[..., W + nr:] @ vb
        o = self.o_proj(o.reshape(NH, T, HD).permute(0, 2, 1).reshape(1, NH * HD, 1, T))   # / RESID_SCALE (folded)
        if self.i == 0:
            x = x * (1 / RESID_SCALE)
        x = x + o
        n = rms_robust(x, self.post_ln, 1)
        return x + self.down_proj(B.silu(self.gate_proj(n), "tanh") * self.up_proj(n))       # / RESID_SCALE (folded)


def subset_head():
    import qwen38_ane_model as M
    t = load_file(str(TARGET_EXPORT / "lm_head.safetensors"))
    q = M.as_quant(t, "lm_head")
    lut, idx, sc = np.asarray(q[0], np.float16), np.asarray(q[1], np.uint8), q[2]
    rank = np.load(VOCAB_RANK)
    sel = rank[rank < idx.shape[0]][:HEAD_N]
    parts = []
    for a in range(0, len(sel), HEAD_PART):
        r = sel[a:a + HEAD_PART]
        Wd = {"h/lut": lut, "h/idx": idx[r]}
        if sc is not None:
            Wd["h/scale"] = np.asarray(sc, np.float16).reshape(-1)[r]
        parts.append(B.QConv(Wd, "h"))
    return parts, sel


class Core(nn.Module):
    def __init__(self, w, mask_emb, parts):
        super().__init__()
        # fc (4096 x 32768) as FC_SPLIT convs over input-channel slices (a 32768-channel conv input fails the ANE compile)
        H = NF // FC_SPLIT
        self.fc = nn.ModuleList(B.QConv({"x/lut": w["fc/lut"], "x/idx": np.ascontiguousarray(w["fc/idx"][:, j * H:(j + 1) * H]),
                                         "x/scale": w["fc/scale"]}, "x") for j in range(FC_SPLIT))
        self.register_buffer("hidden_norm", torch.from_numpy(w["hidden_norm.weight"].astype(np.float16)).view(1, -1, 1, 1))
        self.layers = nn.ModuleList(Layer(w, i) for i in range(L))
        self.register_buffer("norm", torch.from_numpy(w["norm.weight"].astype(np.float16)).view(1, -1, 1, 1))
        self.register_buffer("mask_emb", torch.from_numpy(mask_emb.astype(np.float16)).view(1, -1, 1, 1))
        self.head = nn.ModuleList(parts)

    def context(self, feat, cos, sin, rows):
        H = NF // FC_SPLIT
        y = self.fc[0](feat[:, :H])
        for j in range(1, FC_SPLIT):
            y = y + self.fc[j](feat[:, j * H:(j + 1) * H])
        fused = rms_robust(y, self.hidden_norm, 1)
        return [l.ctx_kv(fused, cos, sin, rows) for l in self.layers]


class DraftEntry(nn.Module):
    def __init__(self, core, T=T):   # q9 patch: block size per entry (draft = T, draft8 = 8 in a T=16 build)
        super().__init__()
        self.core, self.T = core, T

    def names(self):
        ins = ["feat", "ctx_cos", "ctx_sin", "anchor", "q_cos", "q_sin", "mask"] + [f"{s}{i}" for i in range(L) for s in ("kc", "vc")]
        return ins, [f"{s}_new{i}" for i in range(L) for s in ("k", "v")] + ["logits"]

    def example(self):
        z = lambda *s: torch.zeros(*s, dtype=f16)  # noqa: E731
        T = self.T
        return (z(1, NF, 1, R), z(R, HD), z(R, HD), z(1, HID, 1, 1), z(T, HD), z(T, HD), z(T, W + R + T),
                *[z(NKV, W, HD) for _ in range(2 * L)])

    def forward(self, feat, ctx_cos, ctx_sin, anchor, q_cos, q_sin, mask, *ring):
        c, T = self.core, self.T
        kv = c.context(feat, ctx_cos, ctx_sin, R)
        x = torch.cat([anchor, c.mask_emb.expand(1, HID, 1, T - 1)], 3)
        for i, l in enumerate(c.layers[:NL or L]):
            x = l(x, ring[2 * i], ring[2 * i + 1], kv[i][0], kv[i][1], q_cos, q_sin, mask)
        h = rms_robust(x, c.norm, 1)[..., 1:]
        outs = [t for k, v in kv for t in (k, v)]
        outs.append(h.reshape(-1, T - 1).transpose(0, 1) if NO_HEAD else
                    torch.cat([p(h).reshape(-1, T - 1).transpose(0, 1) for p in c.head], 1))
        return tuple(outs)


class CtxEntry(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def names(self):
        return ["feat", "ctx_cos", "ctx_sin"], [f"{s}_new{i}" for i in range(L) for s in ("k", "v")]

    def example(self):
        z = lambda *s: torch.zeros(*s, dtype=f16)  # noqa: E731
        return z(1, NF, 1, RP), z(RP, HD), z(RP, HD)

    def forward(self, feat, ctx_cos, ctx_sin):
        return tuple(t for k, v in self.core.context(feat, ctx_cos, ctx_sin, RP) for t in (k, v))


def main():
    t0 = time.time()
    t = rtn_export()
    w = qdict(t)
    tok = cfg["dflash_config"]["mask_token_id"]
    mask_emb = np.asarray(np.load(MODEL / "embed_tokens_fp16.npy", mmap_mode="r")[tok], np.float32)
    parts, sel = subset_head()
    core = Core(w, mask_emb, parts).eval().to(f16)
    print(f"modules built ({time.time() - t0:.0f}s)", flush=True)
    ents = [("draft", DraftEntry(core))] + ([("draft8", DraftEntry(core, 8))] if T > 8 else []) + [("ctx64", CtxEntry(core))]
    entries = [(n, e, *e.names()) for n, e in ents]
    tag = f"dflash_lut4_h{HEAD_N}{TAG}"
    out = OUT / f"{tag}.aimodel"
    mb = B.save_program(entries, out)
    np.save(OUT / f"{tag}_ids.npy", sel)
    (OUT / f"{tag}.json").write_text(json.dumps({
        "W": W, "T": T, "R": R, "RP": RP, "resid_scale": RESID_SCALE, "lut_f": LUT_F, "feat_scale": FEAT_SCALE,
        "head_n": HEAD_N, "head_ids": f"{tag}_ids.npy", "drafter": str(DRAFTER), "export": str(QEXP),
        "target_export": str(TARGET_EXPORT), "taps": cfg["dflash_config"]["target_layer_ids"],
        "mask_token_id": tok, "rope_theta": cfg["rope_parameters"]["rope_theta"], "mb": round(mb),
        "entries": {n: {"inputs": i, "outputs": o} for n, _, i, o in entries}}, indent=1))
    print(f"built {out} ({mb:.0f} MB, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
