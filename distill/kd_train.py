"""Drafter KD on the mini (MLX GPU) from exact ANE teacher data (kd_feats.py shards).

Same drafter forward as the ANE drafter: block [ids[t], MASK x 15] at positions t..t+15, attending
to the context rows of positions < t (last CTXW) and to its whole block (non-causal). Inputs are the stored fused rows
(fc + hidden_norm of the base drafter on the ANE taps; fc stays frozen). Output head = the ANE drafter's head: the
98304 top-ranked rows of the target build's LUT4 lm_head (effective weights). Loss: top-K KD,
sum_j w_j KL(p~ || q) with p~ = the ANE teacher's top-K probabilities inside the head subset, renormalized.
Eval: mean accepted drafts against the ANE teacher's argmax on hold-out rows (i % 100 == 0).
    python kd_train.py <feats dir> <out dir>   env LR EPOCHS ANCH ACC GAMMA EVAL_EVERY HOLDN CTXW LIMIT INIT SEED OPT"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, random, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
from safetensors.numpy import load_file
H = Path.home()
DR = MODELS / "qwen35-9b-dflash"
FDS, OUT = [Path(p) for p in sys.argv[1].split(":")], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
LR = float(os.environ.get("LR", "3e-5")); EPOCHS = float(os.environ.get("EPOCHS", "1"))
ANCH = int(os.environ.get("ANCH", "48")); ACC = int(os.environ.get("ACC", "4")); GAMMA = float(os.environ.get("GAMMA", "4"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "500")); HOLDN = int(os.environ.get("HOLDN", "120"))
LOGN = int(os.environ.get("LOGN", "25")); CTXW = int(os.environ.get("CTXW", "2048")); LIMIT = int(os.environ.get("LIMIT", "0")); STEPS = int(os.environ.get("STEPS", "0"))
cfg = json.loads((DR / "config.json").read_text())
B = cfg["dflash_config"]["block_size"]; MASK = cfg["dflash_config"]["mask_token_id"]
NH, NKV, HD, EPS = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["rms_norm_eps"]
THETA = cfg["rope_parameters"]["rope_theta"]; NL = cfg["num_hidden_layers"]

# ---- frozen: embeddings (rows gathered per step), subset head ----
EMB = np.load(MODELS / "qwen3.5-9b/embed_tokens_fp16.npy", mmap_mode="r")
SUB = np.load(os.environ.get("SUB_IDS", str(MODELS / "qwen35-9b-ane/dflash/dflash_lut4_h98304_ids.npy"))).astype(np.int64)
HEAD = mx.array(load_file(str(WORK / "kd/qt_src/head.safetensors"))["lm_head.weight"][SUB]).astype(mx.bfloat16)
LUT = np.full(EMB.shape[0], -1, np.int64); LUT[SUB] = np.arange(len(SUB))

# ---- drafter params: trainable = everything except fc / hidden_norm (inputs are fused rows) ----
src = os.environ.get("INIT", str(DR / "model.safetensors"))
ALL = {k: v.astype(mx.float32) for k, v in mx.load(src).items()}
FROZEN = {k: ALL[k] for k in ("fc.weight", "hidden_norm.weight")}
P = {k: ALL[k] for k in sorted(ALL) if k not in FROZEN}
del ALL
mx.eval(P)
print("trainable params", sum(v.size for v in P.values()) / 1e9, "B", flush=True)

# ---- data ----
shards = []
for FD, mf in [(FD, mf) for FD in FDS for mf in sorted(FD.glob("shard_*.meta.json"))]:
    s = mf.name[: -len(".meta.json")]
    shards.append({k: np.load(FD / f"{s}.{k}.npy", mmap_mode="r") for k in ("fused", "ids", "tk_id", "tk_lp")} |
                  {"meta": json.load(open(mf))})
rows = [dict(m, sh=si) for si, s in enumerate(shards) for m in s["meta"]]
if LIMIT:
    rows = rows[:LIMIT]
rows = [r for r in rows if r["n"] - B > r["np"]]
hold = [r for r in rows if r["i"] % 100 == 0][:HOLDN or None]
train = [r for r in rows if r["i"] % 100 != 0]
print(f"train {len(train)} hold {len(hold)} groups {dict((g, sum(r['group'] == g for r in hold)) for g in sorted(set(r['group'] for r in hold)))}", flush=True)


def get(r):
    s = shards[r["sh"]]
    feats = mx.array(np.asarray(s["fused"][r["off"]: r["off"] + r["n"]])).astype(mx.bfloat16)
    ids = np.asarray(s["ids"][r["off"]: r["off"] + r["n"]]).astype(np.int64)
    return s, feats, ids


def teacher_rows(s, r, an):
    """top-K teacher rows for block rows j = 1..B-1 of each anchor: position t + j - 1 -> (nA*(B-1), K) subset idx, lp"""
    pos = (an[:, None] + np.arange(B - 1)[None]).reshape(-1)
    t = r["toff"] + pos - r["np"]
    tid = np.asarray(s["tk_id"][t]); tlp = np.asarray(s["tk_lp"][t]).astype(np.float32)
    return LUT[tid], tlp


def rms(x, w):
    return mx.fast.rms_norm(x, w.astype(x.dtype), EPS)


def lin(x, w):
    return x @ w.astype(mx.bfloat16).T


def rope(x, pos):
    inv = 1.0 / (THETA ** (mx.arange(0, HD, 2, dtype=mx.float32) / HD))
    ang = pos.astype(mx.float32)[:, None] * inv[None]
    c, s = mx.cos(ang), mx.sin(ang)
    x1, x2 = x[..., : HD // 2].astype(mx.float32), x[..., HD // 2:].astype(mx.float32)
    return mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1).astype(x.dtype)


def draft_hidden(P, ctx, ids, anchors):
    """ctx (L, 4096) bf16 fused rows; anchors (nA,) -> final-norm hidden of block rows 1..B-1, (nA*(B-1), 4096)."""
    L = ctx.shape[0]; nA = len(anchors); Q = nA * B
    tokm = np.full((nA, B), MASK, np.int64); tokm[:, 0] = ids[anchors]
    h = mx.array(np.asarray(EMB[tokm.reshape(-1)])).astype(mx.float32)
    an = np.asarray(anchors)
    qpos = (an[:, None] + np.arange(B)[None]).reshape(-1)
    cpos = np.arange(L)
    a_q = np.repeat(an, B)
    vis_ctx = (cpos[None, :] < a_q[:, None]) & (cpos[None, :] >= a_q[:, None] - CTXW)
    blk = np.repeat(np.arange(nA), B)
    mask = mx.array(np.concatenate([vis_ctx, blk[:, None] == blk[None, :]], 1))[None, None]
    qp, cp = mx.array(qpos), mx.array(cpos)
    for i in range(NL):
        p = f"layers.{i}."; a = p + "self_attn."
        x = rms(h.astype(mx.bfloat16), P[p + "input_layernorm.weight"])
        q = rms(lin(x, P[a + "q_proj.weight"]).reshape(Q, NH, HD), P[a + "q_norm.weight"]).transpose(1, 0, 2)
        kb = rms(lin(x, P[a + "k_proj.weight"]).reshape(Q, NKV, HD), P[a + "k_norm.weight"]).transpose(1, 0, 2)
        vb = lin(x, P[a + "v_proj.weight"]).reshape(Q, NKV, HD).transpose(1, 0, 2)
        kc = rms(lin(ctx, P[a + "k_proj.weight"]).reshape(L, NKV, HD), P[a + "k_norm.weight"]).transpose(1, 0, 2)
        vc = lin(ctx, P[a + "v_proj.weight"]).reshape(L, NKV, HD).transpose(1, 0, 2)
        q, kb, kc = rope(q, qp), rope(kb, qp), rope(kc, cp)
        K_ = mx.concatenate([kc, kb], 1)[None]; V_ = mx.concatenate([vc, vb], 1)[None]
        o = mx.fast.scaled_dot_product_attention(q[None], K_, V_, scale=HD ** -0.5, mask=mask)
        h = h + lin(o[0].transpose(1, 0, 2).reshape(Q, NH * HD), P[a + "o_proj.weight"]).astype(mx.float32)
        x = rms(h.astype(mx.bfloat16), P[p + "post_attention_layernorm.weight"]); m = p + "mlp."
        h = h + lin(nn.silu(lin(x, P[m + "gate_proj.weight"])) * lin(x, P[m + "up_proj.weight"]),
                    P[m + "down_proj.weight"]).astype(mx.float32)
    h = rms(h.astype(mx.bfloat16), P["norm.weight"]).reshape(nA, B, -1)[:, 1:]
    return h.reshape(nA * (B - 1), -1)


WJ = mx.array(np.exp(-np.arange(B - 1) / GAMMA).astype(np.float32))


def loss_fn(P, ctx, ids, anchors, tidx, tw, tlogw):
    h = draft_hidden(P, ctx, ids, anchors)
    lq = nn.log_softmax((h @ HEAD.T).astype(mx.float32), axis=-1)                          # (nA*15, 98304)
    lq_t = mx.take_along_axis(lq, tidx, -1)                                                # (nA*15, K)
    kl = (tw * (tlogw - lq_t)).sum(-1).reshape(-1, B - 1)
    return (kl * WJ).sum(1).mean() / WJ.sum()


def tdist(tid, tlp):
    ok = tid >= 0
    p = np.where(ok, np.exp(tlp), 0.0); p /= np.maximum(p.sum(-1, keepdims=True), 1e-9)
    return mx.array(np.where(ok, tid, 0)), mx.array(p.astype(np.float32)), mx.array(np.log(np.maximum(p, 1e-30)).astype(np.float32))


def evaluate(P, stride=4):
    acc = {}
    SIM = int(os.environ.get("EVAL_SIM", "0"))   # > 0: stride 1 + walk the row like the server (advance a+1, a capped at SIM)
    if SIM:
        stride = 1
    for r in hold:
        s, ctx, ids = get(r)
        an = np.arange(r["np"], r["n"] - B, stride)
        arow = []
        for c in range(0, len(an), 96):
            a_ = an[c:c + 96]
            h = draft_hidden(P, ctx, ids, a_)
            pred = SUB[np.array(mx.argmax(h @ HEAD.T, -1))].reshape(-1, B - 1)
            pos = (a_[:, None] + np.arange(B - 1)[None]).reshape(-1)
            lab = np.asarray(s["tk_id"][r["toff"] + pos - r["np"], 0]).reshape(-1, B - 1)
            acc.setdefault(r["group"], []).extend(np.cumprod(pred == lab, 1).sum(1).tolist())
            arow.extend(np.cumprod(pred == lab, 1).sum(1).tolist())
            if os.environ.get("EVAL_TPV"):   # server-like tokens/verify: cycles land per token, 8-row verify caps at 7
                av = np.minimum(np.cumprod(pred == lab, 1).sum(1), int(os.environ.get("EVAL_TPV")))
                acc.setdefault(r["group"] + "_inv", []).extend((1.0 / (av + 1)).tolist())
            if os.environ.get("EVAL_IDS"):
                nxt = ids[(a_[:, None] + 1 + np.arange(B - 1)[None])]
                acc.setdefault(r["group"] + "_vs_text", []).extend(np.cumprod(pred == nxt, 1).sum(1).tolist())
                acc.setdefault(r["group"] + "_text=argmax", []).extend((nxt == lab).mean(1).tolist())
        if SIM and arow:
            p = 0; cyc = tok = 0
            while p < len(arow):
                k = min(arow[p], SIM); cyc += 1; tok += k + 1; p += k + 1
            acc.setdefault(r["group"] + "_simtok", []).append(tok); acc.setdefault(r["group"] + "_simcyc", []).append(cyc)
        mx.clear_cache()
    for g in [g for g in acc if g.endswith("_simtok")]:
        acc[g[:-7] + "_sim_tpv"] = [sum(acc.pop(g)) / sum(acc.pop(g[:-7] + "_simcyc"))]
    out = {g: round(float(np.mean(v)), 3) for g, v in acc.items()}
    out["all"] = round(float(np.mean([x for v in acc.values() for x in v])), 3)
    return out


def save(P, name):
    import gc; gc.collect(); mx.clear_cache()
    d = OUT / name; d.mkdir(exist_ok=True)
    mx.save_safetensors(str(d / "model.safetensors"), {k: v.astype(mx.bfloat16) for k, v in (P | FROZEN).items()},
                        metadata={"format": "mlx"})
    for f in ("config.json", "README.md"):
        if (DR / f).exists():
            (d / f).write_text((DR / f).read_text())


log = open(OUT / "train.log", "a")


def L_(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()


steps = STEPS or int(EPOCHS * len(train) / ACC)
sched = optim.join_schedules([optim.linear_schedule(0, LR, 50), optim.cosine_decay(LR, max(1, steps - 50), LR * 0.1)], [50])
opt = optim.Adafactor(learning_rate=sched, relative_step=False, scale_parameter=False) if os.environ.get("OPT") == "adafactor" \
    else optim.AdamW(learning_rate=sched, weight_decay=0.0)
vg = mx.value_and_grad(loss_fn)
L_(f"steps {steps} lr {LR} acc {ACC} anch {ANCH} gamma {GAMMA} ctxw {CTXW} opt {os.environ.get('OPT', 'adamw')}")
if os.environ.get("EVAL0", "1") == "1":
    e0 = evaluate(P); L_("eval step 0", e0); best = e0["all"]
else:
    best = float(os.environ.get("BEST", "-1"))
START = int(os.environ.get("START", "0"))
rng = random.Random(int(os.environ.get("SEED", "0")) + START); order = []; t0 = time.time(); run = []
for step in range(START, steps):
    gacc = None
    for _ in range(ACC):
        if not order:
            order = train[:]; rng.shuffle(order)
        r = order.pop()
        s, ctx, ids = get(r)
        lo, hi = r["np"], r["n"] - B
        an = np.asarray(sorted(rng.sample(range(lo, hi), min(ANCH, hi - lo))))
        tidx, tw, tlogw = tdist(*teacher_rows(s, r, an))
        loss, g = vg(P, ctx, ids, an, tidx, tw, tlogw)
        g = tree_map(lambda x: x / ACC, g)
        gacc = g if gacc is None else tree_map(lambda a, b: a + b, gacc, g)
        mx.eval(gacc, loss); run.append(loss.item())
    gacc, _ = optim.clip_grad_norm(gacc, 1.0)
    P = opt.apply_gradients(gacc, P)
    mx.eval(P, opt.state)
    mx.clear_cache()
    if (step + 1) % LOGN == 0:
        L_(f"step {step + 1}/{steps} kl {np.mean(run[-LOGN * ACC:]):.4f} lr {float(sched(step)):.2e} {time.time() - t0:.0f}s"
           f" mem {mx.get_peak_memory() / 2**30:.1f}G")
    if (step + 1) % EVAL_EVERY == 0 or step + 1 == steps:
        ev = evaluate(P); L_(f"eval step {step + 1}", ev)
        if ev["all"] > best:
            best = ev["all"]; save(P, "best"); L_("  best", best, f"step {step + 1}")
        else:
            save(P, "last"); L_(f"  last step {step + 1}")
L_("TRAIN_DONE best", best)
