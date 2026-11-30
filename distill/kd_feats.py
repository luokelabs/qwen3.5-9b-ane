"""Exact ANE teacher data for drafter KD: every corpus row (prompt + answer, <= MAXLEN tokens) teacher-forced through the
ANE tap target (v16 build). Prompt by feed() (prefill entries); answer by T-row verify calls, which give logits for
every row. Stored per shard of SHARD rows (numpy, mmap-able):
  fused (N, 4096) fp16  = hidden_norm(fc(taps)) of the base drafter (fc frozen), every position
  ids (N,) int32
  tk_id / tk_lp (M, K)   = teacher top-K token ids (int32) / log-probs (fp16, full-vocab softmax) at answer positions
                           np .. n-1 (row p predicts token p+1)
  meta.json              = per row: off, n, np, toff (first top-K row), i, group
    python kd_feats.py <corpus.jsonl> <out dir>   env K MAXLEN SHARD"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
H = Path.home(); SRC = MODELS / "qwen3.5-9b"
BUILD = os.environ.get("BUILD", str(MODELS / "qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_kvv8"))
K, MAXLEN, SHARD = int(os.environ.get("K", "64")), int(os.environ.get("MAXLEN", "1024")), int(os.environ.get("SHARD", "1000"))
os.environ.update(MODEL=str(SRC), SILU="tanh", MLP_SILU="tanh", GDN_SQ="16", GDN_SV="64", MLP_DS="1", MLP_DS_DYN="0",
                  V3_KV_IN="1", V3_PREFILL="0", EMBED_NPY=str(SRC / "embed_tokens_fp16.npy"), RUNTIME="coreai")
sys.path.insert(0, str(FORGE / "scripts")); sys.path.insert(0, str(REPO / "runtime"))
import qwen38_server as S
from safetensors import safe_open
src, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
with safe_open(MODELS / "qwen35-9b-dflash/model.safetensors", "pt") as f:
    fcw = f.get_tensor("fc.weight").float(); hn = f.get_tensor("hidden_norm.weight").float()
e = S.Engine(S.parse(["--hf", str(SRC), "--model-dir", BUILD, "--ctx", "8192", "--runtime", "coreai",
                      "--kv-cache-dtype", "auto", "--plain"]))
m = e.model; T = m.T
print("target taps", m.taps, "T", T, flush=True)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
fcw16, hn_d = fcw.to(DEV, torch.float16), hn.to(DEV)
def fuse(F):
    x = (torch.from_numpy(np.ascontiguousarray(F, np.float16)).to(DEV) @ fcw16.T).float()
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * hn_d).half().cpu().numpy()
def topk(lg):
    x = torch.from_numpy(np.ascontiguousarray(lg)).to(DEV).float()
    lse = torch.logsumexp(x, -1, keepdim=True)
    v, idx = x.topk(K, -1)
    return idx.int().cpu().numpy(), (v - lse).half().cpu().numpy()
rows = [json.loads(l) for l in open(src)]
done = {int(p.stem.split("_")[1]) for p in out.glob("shard_*.done")}
t0 = time.time(); ntok = 0
for s0 in range(0, len(rows), SHARD):
    sh = s0 // SHARD
    if sh in done:
        continue
    FU, ID, TI, TL, META = [], [], [], [], []
    off = toff = 0
    for r in rows[s0:s0 + SHARD]:
        p, a = list(r["prompt_ids"]), list(r["answer_ids"])
        a = a[: max(0, MAXLEN - len(p))]
        if len(a) < 2:
            continue
        m.reset(); e.fed, e.snaps = [], {}
        F = []
        m.feed(p, on_features=lambda f, pos: F.append(np.asarray(f)))
        for s in range(0, len(a), T):
            blk = a[s:s + T]
            lg = m.call(blk)[: len(blk)]
            F.append(np.asarray(m.features(len(blk))))
            ti, tl = topk(lg); TI.append(ti); TL.append(tl)
            m.accept(len(blk))
        n = len(p) + len(a)
        FU.append(fuse(np.concatenate(F)[:n])); ID.append(np.asarray(p + a, np.int32))
        META.append({"off": off, "n": n, "np": len(p), "toff": toff, "i": r["i"], "group": r["group"]})
        off += n; toff += len(a); ntok += n
    np.save(out / f"shard_{sh:03d}.fused.npy", np.concatenate(FU)); np.save(out / f"shard_{sh:03d}.ids.npy", np.concatenate(ID))
    np.save(out / f"shard_{sh:03d}.tk_id.npy", np.concatenate(TI)); np.save(out / f"shard_{sh:03d}.tk_lp.npy", np.concatenate(TL))
    json.dump(META, open(out / f"shard_{sh:03d}.meta.json", "w"))
    (out / f"shard_{sh:03d}.done").touch()
    print(f"shard {sh} rows {len(META)} tok {off}  total {ntok} tok {time.time() - t0:.0f}s ({ntok / (time.time() - t0):.0f} tok/s)", flush=True)
print("FEATS_DONE", flush=True)
