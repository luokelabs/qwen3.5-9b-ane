"""Offline MTP variants on dumped ANE target hidden states (mtp_accept_study.py DUMP=...): acceptance tau_k for
full attention vs a sliding window, BF16/FP16 weights vs LUT4 per-tensor + pcs (RTN, activation-weighted codebook).
Also exports the LUT4 MTP (lut / idx / scale per matrix) for the Core AI build.
usage: python mtp_offline.py <dump dir> <out.json> [export dir]"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(FORGE / "scripts"))
from mtp_ref import MTP, chain_drafts, simulate, rms
import qwen3_lut_common as L

DUMP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
EXPORT = Path(sys.argv[3]) if len(sys.argv) > 3 else None
SRC = Path(os.environ.get("SRC", str(MODELS / "qwen3.5-9b")))
DEPTH = 7
data = {f.stem: np.load(f) for f in sorted(DUMP.glob("*.npz"))}
mtp = MTP(SRC)
MATS = ["fc"] + [f"layer.{n}" for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]


def get_w(name):
    return mtp.fc if name == "fc" else mtp.w[name[6:] + ".weight"]


def set_w(name, t):
    if name == "fc":
        mtp.fc = t
    else:
        mtp.w[name[6:] + ".weight"] = t


@torch.no_grad()
def act_energy():
    """diag(X^T X) per matrix input over every dump's teacher-forced step-1 rows (the activation-weighted codebook)."""
    e = {n: 0 for n in MATS}
    for d in data.values():
        toks = torch.tensor(np.concatenate([d["ids"], d["gen"]]))
        hs = mtp.norm_target(torch.from_numpy(d["y"][: len(toks)].astype(np.float32)))
        N = len(toks)
        cat = torch.cat([rms(mtp.embed(toks[1:]), mtp.n_e, mtp.eps), rms(hs[: N - 1], mtp.n_h, mtp.eps)], -1)
        e["fc"] = e["fc"] + cat.float().pow(2).sum(0)
        x = cat @ mtp.fc.T
        w = mtp.w
        hn = rms(x, w["input_layernorm.weight"], mtp.eps)
        for n in ("q_proj", "k_proj", "v_proj"):
            e[f"layer.self_attn.{n}"] = e[f"layer.self_attn.{n}"] + hn.float().pow(2).sum(0)
        J = torch.arange(N - 1)
        q, k, v, gate = mtp.qkv(x, (J + 1).tolist())
        a = mtp.attend(q, [k], [v], [J[:, None] >= J[None, :]])
        a = a.transpose(0, 1).reshape(N - 1, -1) * torch.sigmoid(gate)
        e["layer.self_attn.o_proj"] = e["layer.self_attn.o_proj"] + a.float().pow(2).sum(0)
        x = x + a @ w["self_attn.o_proj.weight"].T
        hn = rms(x, w["post_attention_layernorm.weight"], mtp.eps)
        for n in ("gate_proj", "up_proj"):
            e[f"layer.mlp.{n}"] = e[f"layer.mlp.{n}"] + hn.float().pow(2).sum(0)
        m = torch.nn.functional.silu(hn @ w["mlp.gate_proj.weight"].T) * (hn @ w["mlp.up_proj.weight"].T)
        e["layer.mlp.down_proj"] = e["layer.mlp.down_proj"] + m.float().pow(2).sum(0)
    return e


def evaluate(label, window=None):
    tot = {k: [0, 0] for k in range(1, DEPTH + 1)}
    per = {}
    t0 = time.time()
    for name, d in data.items():
        ids, gen = list(d["ids"]), list(d["gen"])
        toks = torch.tensor(ids + gen)
        hs = mtp.norm_target(torch.from_numpy(d["y"][: len(toks)].astype(np.float32)))
        dr = chain_drafts(mtp, toks, hs, len(ids), DEPTH, window=window)
        r = {}
        for k in range(1, DEPTH + 1):
            c, mk = simulate(toks, dr, len(ids), k)
            r[k] = round(mk / c, 3); tot[k][0] += c; tot[k][1] += mk
        per[name] = r
    allk = {k: round(v[1] / v[0], 3) for k, v in tot.items()}
    print(f"{label:28s} tau {allk}  ({time.time() - t0:.0f}s)", flush=True)
    return {"all": allk, "per_prompt": per}


res = {"prompts": {n: {"prompt": int(len(d["ids"])), "gen": int(len(d["gen"]))} for n, d in data.items()}}
res["fp16_full"] = evaluate("fp16 full attention")
res["fp16_w2048"] = evaluate("fp16 window 2048", 2048)
orig = {n: get_w(n).clone() for n in MATS}
energy = act_energy()
spec = L.FORMATS["LUT4 per-tensor + pcs"][1]
exported, snrs = {}, {}
for n in MATS:
    w = orig[n].float().cpu()
    rnd = L.make_rounder(w, spec, cw=energy[n].float().cpu(), device=torch.device("cpu"), seed=0)
    q = rnd(w)
    e = energy[n].float().cpu()
    err = ((w - q).pow(2) * e).sum() / (w.pow(2) * e).sum()
    snrs[n] = round(float(-10 * torch.log10(err)), 2)
    set_w(n, q.to(mtp.dev, mtp.dt))
    if EXPORT is not None:
        lut, idx, sc = L.encode(rnd, q)
        exported[n] = (lut, idx, sc)
print("LUT4 activation-weighted SNR dB", snrs, flush=True)
res["lut4_snr_db"] = snrs
res["lut4_full"] = evaluate("lut4 RTN full attention")
res["lut4_w2048"] = evaluate("lut4 RTN window 2048", 2048)
if EXPORT is not None:
    from safetensors.torch import save_file
    EXPORT.mkdir(parents=True, exist_ok=True)
    t = {}
    for n, (lut, idx, sc) in exported.items():
        t[f"{n}.lut"], t[f"{n}.idx"] = lut.contiguous(), idx.contiguous()
        if sc is not None:
            t[f"{n}.scale"] = sc.contiguous()
    save_file(t, str(EXPORT / "mtp_lut4.safetensors"), metadata={"format": "LUT4 per-tensor + pcs", "method": "rtn aw"})
    print("exported", EXPORT / "mtp_lut4.safetensors", flush=True)
OUT.write_text(json.dumps(res, indent=1))
print("WROTE", OUT)
