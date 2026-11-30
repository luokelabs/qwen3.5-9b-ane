"""Core AI build of the Qwen3.5-9B MTP draft head (vLLM qwen3_5_mtp semantics, mtp_ref.py) for the ANE:
x = fc(cat(rms(e) (1 + w_e), rms(h) (1 + w_h))); one gated full-attention decoder layer over a host-owned sliding-window
ring (W slots) + the call's own rows; hid = rms(x) (1 + w_mtp_norm); hx = hid / (1 + w_final) -> the target's head_T8
input (its final norm then gives logits proportional to lm_head(hid): same argmax, no head copy).
Entries (one package, shared LUT4 weights from mtp_offline.py's export):
  draft  T=8 rows : e, h (1, 4096, 1, 8), cos / sin (8, 64), mask (8, W + 8), kc / vc (4, W, 256)
                    -> k_new / v_new (4, 8, 256), hid, hx (1, 4096, 1, 8)
  ctx64  64 rows  : e, h (1, 4096, 1, 64), cos / sin (64, 64) -> k_new / v_new (4, 64, 256)   (K / V only: no attention)
Numerics as the target build (forge-9b coreai/qwen38_coreai_build.py): scale-free rms_hidden, (1 + w) norm gains, tanh
SiLU, head-major GQA rows, exact LUT injection.
    env: MTP_EXPORT (dir with mtp_lut4.safetensors), MODEL (HF dir), OUT (dir), W (ring slots, default 2048)
    usage: python mtp_coreai_build.py"""
from __future__ import annotations
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open

FORGE = Path(os.path.expanduser(os.environ.get("FORGE", "~/forge-9b")))
sys.path.insert(0, str(FORGE / "coreai"))
sys.path.insert(0, str(FORGE / "scripts"))
import qwen38_coreai_build as B  # noqa: E402  (QConv, rms_hidden, rms_last, silu, save_program)

E = os.path.expanduser
MTP_EXPORT = Path(E(os.environ.get("MTP_EXPORT", f"{WORK}/mtp_export")))
MODEL = Path(E(os.environ["MODEL"]))
OUT = Path(E(os.environ.get("OUT", f"{MODELS}/qwen35-9b-ane/mtp")))
W = int(os.environ.get("W", "2048"))
HEAD_N = int(os.environ.get("HEAD_N", "0"))          # > 0: add entry draft_s = draft + the top-HEAD_N rows of the
VOCAB_RANK = os.environ.get("VOCAB_RANK", "")        # target's LUT4 lm_head (rows by vocab_rank.npy), logits out
TARGET_EXPORT = os.environ.get("EXPORT_DIR", "")      # GPTQ export of the target (lm_head.safetensors)
HEAD_PART = 31040
TAG = os.environ.get("TAG", "")                       # package / ids file name suffix
T, RP = 8, 64
f16 = torch.float16
torch.set_grad_enabled(False)
cfg = json.loads((MODEL / "config.json").read_text())["text_config"]
nh, nkv, hd, hid_n = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["hidden_size"]
grp = nh // nkv
rot = int(hd * cfg["rope_parameters"]["partial_rotary_factor"])


def small_tensors():
    idx = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    want = ["mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight",
            "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
            "model.language_model.norm.weight"]
    out = {}
    for k in want:
        with safe_open(str(MODEL / idx[k]), "pt") as f:
            out[k] = f.get_tensor(k).float().numpy()
    return out


def quant_dict():
    """{key/lut, key/idx, key/scale} for QConv from the LUT4 export."""
    d = {}
    with safe_open(str(MTP_EXPORT / "mtp_lut4.safetensors"), "np") as f:
        for k in f.keys():
            name, part = k.rsplit(".", 1)
            v = f.get_tensor(k)
            d[f"{name}/{part}"] = v.astype(np.float16) if part != "idx" else v.astype(np.uint8)
    return d


def gain(v):  # (1 + w) as a conv-layout buffer
    return torch.from_numpy((1 + v).astype(np.float16)).view(1, -1, 1, 1)


class Core(nn.Module):
    def __init__(self, Wq, s):
        super().__init__()
        self.fc = B.QConv(Wq, "fc")
        L = "layer.self_attn."
        self.q, self.k, self.v, self.o = (B.QConv(Wq, L + f"{m}_proj") for m in "qkvo")
        self.gate, self.up, self.down = (B.QConv(Wq, f"layer.mlp.{m}_proj") for m in ("gate", "up", "down"))
        self.register_buffer("ne", gain(s["mtp.pre_fc_norm_embedding.weight"]))
        self.register_buffer("nhid", gain(s["mtp.pre_fc_norm_hidden.weight"]))
        self.register_buffer("ln1", gain(s["mtp.layers.0.input_layernorm.weight"]))
        self.register_buffer("ln2", gain(s["mtp.layers.0.post_attention_layernorm.weight"]))
        self.register_buffer("qn", torch.from_numpy((1 + s["mtp.layers.0.self_attn.q_norm.weight"]).astype(np.float16)))
        self.register_buffer("kn", torch.from_numpy((1 + s["mtp.layers.0.self_attn.k_norm.weight"]).astype(np.float16)))
        self.register_buffer("nout", gain(s["mtp.norm.weight"]))
        g = (1 + s["mtp.norm.weight"]) / (1 + s["model.language_model.norm.weight"])
        self.register_buffer("nhx", torch.from_numpy(g.astype(np.float16)).view(1, -1, 1, 1))

    def fused(self, e, h):
        return self.fc(torch.cat([B.rms_hidden(e, self.ne), B.rms_hidden(h, self.nhid)], 1))

    @staticmethod
    def rope(t, cos, sin, rows):
        c3, s3 = cos.reshape(rows, 1, rot), sin.reshape(rows, 1, rot)
        r, rest = t[..., :rot], t[..., rot:]
        return torch.cat([r * c3 + torch.cat([-r[..., rot // 2:], r[..., :rot // 2]], -1) * s3, rest], -1)

    def kv(self, hn, cos, sin, rows):
        tm = lambda x, c: x.reshape(c, rows).transpose(0, 1)  # noqa: E731  (1, c, 1, rows) -> (rows, c)
        kh = B.rms_last(tm(self.k(hn), nkv * hd).reshape(rows, nkv, hd), self.kn)
        vh = tm(self.v(hn), nkv * hd).reshape(rows, nkv, hd)
        return self.rope(kh, cos, sin, rows).permute(1, 0, 2), vh.permute(1, 0, 2)   # (nkv, rows, hd)


class DraftEntry(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.c = core

    def names(self):
        return ["e", "h", "cos", "sin", "mask", "kc", "vc"], ["k_new", "v_new", "hid", "hx"]

    def example(self):
        z = lambda *s: torch.zeros(*s, dtype=f16)  # noqa: E731
        return (z(1, hid_n, 1, T), z(1, hid_n, 1, T), z(T, rot), z(T, rot), z(T, W + T), z(nkv, W, hd), z(nkv, W, hd))

    def forward(self, e, h, cos, sin, mask, kc, vc):
        kb, vb, x = self.layer(e, h, cos, sin, mask, kc, vc)
        c = self.c
        return kb, vb, B.rms_hidden(x, c.nout), B.rms_hidden(x, c.nhx)

    def layer(self, e, h, cos, sin, mask, kc, vc):
        c = self.c
        x = c.fused(e, h)
        hn = B.rms_hidden(x, c.ln1)
        tm = lambda t, ch: t.reshape(ch, T).transpose(0, 1)  # noqa: E731
        qg = tm(c.q(hn), 2 * nh * hd).reshape(T, nh, 2 * hd)
        qh, gate = B.rms_last(qg[:, :, :hd], c.qn), qg[:, :, hd:].reshape(T, nh * hd)
        qh = c.rope(qh, cos, sin, T)
        kb, vb = c.kv(hn, cos, sin, T)
        qg4 = qh.permute(1, 0, 2).reshape(nkv, grp * T, hd)                       # rows (g, t) per KV head
        s = torch.cat([qg4 @ kc.transpose(1, 2), qg4 @ kb.transpose(1, 2)], 2) * hd ** -0.5
        s = s + mask.repeat(grp, 1)
        p = torch.softmax(s, -1)
        o = p[..., :W] @ vc + p[..., W:] @ vb                                       # (nkv, grp * T, hd)
        o = o.reshape(nh, T, hd).permute(1, 0, 2).reshape(T, nh * hd) * torch.sigmoid(gate)
        x = x + c.o(o.transpose(0, 1).reshape(1, nh * hd, 1, T))
        hn = B.rms_hidden(x, c.ln2)
        x = x + c.down(B.silu(c.gate(hn), "tanh") * c.up(hn))
        return kb, vb, x


class DraftSEntry(DraftEntry):
    """draft + a vocabulary-subset head: logits (T, HEAD_N) over the ranked rows of the target's LUT4 lm_head, applied
    to hid (= the target's final-norm output up to a per-row scale: same argmax as the full head over those rows)."""
    def __init__(self, core, parts):
        super().__init__(core)
        self.parts = nn.ModuleList(parts)

    def names(self):
        return ["e", "h", "cos", "sin", "mask", "kc", "vc"], ["k_new", "v_new", "hid", "logits"]

    def forward(self, e, h, cos, sin, mask, kc, vc):
        kb, vb, x = self.layer(e, h, cos, sin, mask, kc, vc)
        hid = B.rms_hidden(x, self.c.nout)
        return kb, vb, hid, torch.cat([q(hid).reshape(-1, T).transpose(0, 1) for q in self.parts], 1)


def subset_head():
    from safetensors.torch import load_file
    sys.path.insert(0, str(FORGE / "scripts"))
    import qwen38_ane_model as M
    t = load_file(str(Path(E(TARGET_EXPORT)) / "lm_head.safetensors"))
    q = M.as_quant(t, "lm_head")
    lut, idx, sc = np.asarray(q[0], np.float16), np.asarray(q[1], np.uint8), q[2]
    rows = idx.shape[0]
    rank = np.load(E(VOCAB_RANK))
    sel = rank[rank < rows][:HEAD_N]
    parts = []
    for a in range(0, len(sel), HEAD_PART):
        r = sel[a:a + HEAD_PART]
        Wd = {"h/lut": lut, "h/idx": idx[r]}
        if sc is not None:
            Wd["h/scale"] = np.asarray(sc, np.float16).reshape(-1)[r]
        parts.append(B.QConv(Wd, "h"))
    np.save(OUT / f"mtp_head{HEAD_N}{TAG}_ids.npy", sel)
    return parts, sel


class CtxEntry(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.c = core

    def names(self):
        return ["e", "h", "cos", "sin"], ["k_new", "v_new"]

    def example(self):
        z = lambda *s: torch.zeros(*s, dtype=f16)  # noqa: E731
        return z(1, hid_n, 1, RP), z(1, hid_n, 1, RP), z(RP, rot), z(RP, rot)

    def forward(self, e, h, cos, sin):
        c = self.c
        hn = B.rms_hidden(c.fused(e, h), c.ln1)
        return c.kv(hn, cos, sin, RP)


def main():
    t0 = time.time()
    core = Core(quant_dict(), small_tensors()).eval().to(f16)
    entries = []
    ents = [("draft", DraftEntry(core)), ("ctx64", CtxEntry(core))]
    if HEAD_N:
        parts, sel = subset_head()
        ents.append(("draft_s", DraftSEntry(core, parts).eval().to(f16)))
    for name, e in ents:
        ins, outs = e.names()
        entries.append((name, e, ins, outs))
    out = OUT / (f"mtp_lut4_h{HEAD_N}{TAG}.aimodel" if HEAD_N else "mtp_lut4.aimodel")
    mb = B.save_program(entries, out)
    out.with_suffix(".json").write_text(json.dumps({"head_n": HEAD_N, "head_ids": f"mtp_head{HEAD_N}{TAG}_ids.npy" if HEAD_N else None,
        "W": W, "T": T, "RP": RP, "rot": rot, "nkv": nkv, "hd": hd, "hidden": hid_n,
        "rope_theta": cfg["rope_parameters"]["rope_theta"], "export": str(MTP_EXPORT), "model": str(MODEL),
        "mb": round(mb), "entries": {n: {"inputs": i, "outputs": o} for n, _, i, o in entries}}, indent=1))
    print(f"built {out} ({mb:.0f} MB, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
