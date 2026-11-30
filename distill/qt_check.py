"""Is the MLX model of the ANE build (qt_model) a stand-in for the ANE target?  Two steps:
  ane: forge venv, ANE target teacher-forced over N mini-generated answers -> /tmp/qt_ref.npz (logits + taps, answer rows)
  mlx: mlx venv, same ids through qt_model and the bf16 original -> KL(ANE || x), top-1 agreement, tap cosine"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, sys, time
import numpy as np
H = os.path.expanduser("~"); N = int(os.environ.get("N", "4")); R = int(os.environ.get("R", "160"))
mode = sys.argv[1]
if mode == "ane":
    from pathlib import Path
    SRC = MODELS / "qwen3.5-9b"; BUILD = os.environ.get("BUILD", f"{MODELS}/qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_kvv8")
    os.environ.update(MODEL=str(SRC), SILU="tanh", MLP_SILU="tanh", GDN_SQ="16", GDN_SV="64", MLP_DS="1", MLP_DS_DYN="0",
                      V3_KV_IN="1", V3_PREFILL="0", EMBED_NPY=str(SRC / "embed_tokens_fp16.npy"), RUNTIME="coreai")
    sys.path.insert(0, f"{FORGE}/scripts"); sys.path.insert(0, f"{REPO}/runtime")
    import qwen38_server as S
    e = S.Engine(S.parse(["--hf", str(SRC), "--model-dir", BUILD, "--ctx", "8192", "--runtime", "coreai",
                          "--kv-cache-dtype", "auto", "--plain"]))
    m = e.model; print("taps", m.taps, "T", m.T, flush=True)
    rows = [json.loads(l) for l in open(f"{WORK}/ft/corpus3.jsonl")][:N]
    out = {}
    for k, r in enumerate(rows):
        p = e.render([{"role": "user", "content": r["prompt"]}], None, {"enable_thinking": False})
        a = e.tok.encode(r["text"], add_special_tokens=False)[:R]
        m.reset(); e.fed, e.snaps = [], {}
        m.feed(p)
        L, F = [], []
        for s in range(0, len(a), m.T):
            blk = a[s:s + m.T]
            L.append(m.call(blk)[: len(blk)].astype(np.float16)); F.append(m.features(len(blk)).astype(np.float16))
            m.accept(len(blk))
        out[f"ids{k}"] = np.asarray(p + a, np.int32); out[f"np{k}"] = np.int32(len(p))
        out[f"lg{k}"] = np.concatenate(L); out[f"ft{k}"] = np.concatenate(F)
        print(k, len(p), len(a), flush=True)
    out["taps"] = np.asarray(m.taps)
    np.savez("/tmp/qt_ref.npz", **out); print("REF_DONE")
else:
    import mlx.core as mx
    from mlx import nn
    from mlx_lm import load
    sys.path.insert(0, os.path.expanduser(os.environ.get("DFLASH_SRC", "~/dflash")))
    import dflash.model_mlx as DM
    z = np.load("/tmp/qt_ref.npz"); taps = [int(t) for t in z["taps"]]
    for path in sys.argv[2:]:
        model, _ = load(path); DM._patch_model(model, taps)
        kl, agr, cos = [], [], []
        for k in range(N):
            ids, n0 = z[f"ids{k}"], int(z[f"np{k}"])
            lg = model(mx.array(ids)[None])[0, n0:].astype(mx.float32)
            ft = mx.concatenate([t[0] for t in model._hidden_states], -1)[n0:].astype(mx.float32)
            ref = mx.array(z[f"lg{k}"].astype(np.float32)); rf = mx.array(z[f"ft{k}"].astype(np.float32))
            lp, lq = nn.log_softmax(ref, -1), nn.log_softmax(lg, -1)
            kl.append(np.asarray(mx.sum(mx.exp(lp) * (lp - lq), -1)))
            agr.append(np.asarray(mx.argmax(ref, -1) == mx.argmax(lg, -1)))
            d = 4096
            for j in range(len(taps)):
                a_, b_ = rf[:, j*d:(j+1)*d], ft[:, j*d:(j+1)*d]
                cos.append(float(mx.mean(mx.sum(a_*b_, -1) / (mx.linalg.norm(a_, axis=-1) * mx.linalg.norm(b_, axis=-1) + 1e-6))))
        kl, agr = np.concatenate(kl), np.concatenate(agr)
        print(f"{os.path.basename(path.rstrip(chr(47)))}: KL(ANE||x) mean {kl.mean():.4f} median {np.median(kl):.4f}  top1 agree {agr.mean():.3f}  tap cos min {min(cos):.4f} mean {np.mean(cos):.4f}  rows {len(kl)}", flush=True)
        del model; mx.clear_cache()
