"""ANE + GPU layer-pipelined prefill for the q9 v16 build: layers 0..S-1 on the ANE in 64-row prefill calls, layers
S..31 on the GPU through MLX with the build's exact effective weights ($Q9_MODELS/qwen35-9b-ane/gpu_half, written by
gh_extract.py), the two halves overlapped (the GPU takes R-row batches of the ANE's layer-S output while the ANE runs
the next blocks). At the end the GPU half's KV rows and DeltaNet states go into the ANE caches, so decoding continues on
the ANE as after an ANE prefill.

Server use (qwen38_server.py, env PP=1): PP.segment(ids, i, L, cuts, ingest, hybrid, on_snap) feeds positions [i, L)
from the model's current state (pending verify rows are first committed by one ANE-only block), with
  - the server's snapshot cuts: ANE blocks and GPU batches end at every cut; on_snap(cut, key, model_snapshot) gets the
    full model state at the cut (chunks 0..S/4-1 from the ANE, the rest from the GPU), in order, after the drafter has
    every feature row before the cut;
  - drafter features: the rows ingest.wants() asks for (taps 1..13 from the ANE, 17..29 + the last layer's y from the
    GPU), delivered in position order.
Returns the last token's logits (ANE head).
    check: python pp_prefill.py   (env NT ND S R)"""
from __future__ import annotations
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import os, sys, time, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
if os.environ.get("MLX_SITE"):  # mlx from another venv when the forge venv has none (serve_q9.sh sets it)
    sys.path.append(os.environ["MLX_SITE"])
import mlx.core as mx
from mlx import nn
from mlx_lm.models import qwen3_5 as Q
from mlx_lm.models.cache import KVCache, ArraysCache
from mlx_lm.models.base import create_attention_mask
from safetensors.numpy import load_file

WDIR = Path(os.path.expanduser(os.environ.get("PP_WEIGHTS", f"{MODELS}/qwen35-9b-ane/gpu_half")))
GDN_SV = float(os.environ.get("GDN_SV", "64"))


def text_args(hf: Path):
    c = json.loads((Path(hf) / "config.json").read_text())
    return Q.TextModelArgs.from_dict(c.get("text_config", c))



def conv3_get(buf):
    """The 3 DeltaNet conv history rows (3, cdim) of an ANE conv state: (P + 3, cdim), or channel-major
    (1, cdim, 1, P + 3) in GDN_CM builds (M4)."""
    return np.ascontiguousarray(buf[0, :, 0, :3].T) if buf.ndim == 4 else np.array(buf[:3])


def conv3_set(buf, rows):
    """Write the 3 conv history rows (3, cdim) into an ANE conv state (either layout), zeros after them."""
    buf[:] = 0
    if buf.ndim == 4:
        buf[0, :, 0, :3] = rows.T
    else:
        buf[:3] = rows

class GPUHalf:
    """Layers S..31 as mlx-lm DecoderLayers in fp16 (the ANE's activation precision). Call only from one thread."""

    def __init__(self, hf: Path, S: int):
        self.S, self.args = S, text_args(hf)
        self.layers = []
        for i in range(S, 32):
            l = Q.DecoderLayer(self.args, i)
            w = load_file(str(WDIR / f"layer_{i:02d}.safetensors"))
            l.load_weights([(k, mx.array(v)) for k, v in w.items()], strict=True)
            l.set_dtype(mx.float16, lambda dt: mx.issubdtype(dt, mx.floating))
            if l.is_linear:
                l.linear_attn.A_log = mx.array(w["linear_attn.A_log"])        # fp32 as in mlx-lm
            l.eval()                                     # training mode skips the gated-delta Metal kernel
            self.layers.append(l)
        if os.environ.get("PP_QBITS"):          # optional: affine re-quantization of the effective weights (speed test)
            for l in self.layers:
                nn.quantize(l, group_size=64, bits=int(os.environ["PP_QBITS"]),
                            class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and mod.weight.shape[0] > 64)
        mx.eval([l.parameters() for l in self.layers])
        self.reset()

    def reset(self):
        self.cache = [ArraysCache(size=2) if l.is_linear else KVCache() for l in self.layers]

    def load(self, hist):
        """State at a position from the ANE (PP._ane_history): per layer ("gdn", conv (3, cdim), rec (nv, dk, dv)
        x GDN_SV) or ("att", k (nkv, n, hd), v (nkv, n, hd))."""
        self.reset()
        arrs = []
        for (kind, a, b), c in zip(hist, self.cache):
            if kind == "gdn":
                c[0] = mx.array(a)[None]
                c[1] = (mx.transpose(mx.array(b).astype(mx.float32), (0, 2, 1)) / GDN_SV)[None]
                arrs += [c[0], c[1]]
            elif a.shape[1]:
                k, v = c.update_and_fetch(mx.array(a)[None], mx.array(b)[None])
                arrs += [k, v]
        mx.eval(arrs)

    def run(self, h: np.ndarray, taps=()):
        """h (n, 4096) fp16 layer-S input rows -> (final hidden (n, 4096), {tap layer: output rows}) as mx arrays."""
        x = mx.array(h)[None]
        fa = next(c for c, l in zip(self.cache, self.layers) if not l.is_linear)
        fm = create_attention_mask(x, fa)
        out = {}
        for li, (l, c) in enumerate(zip(self.layers, self.cache)):
            x = l(x, mask=None if l.is_linear else fm, cache=c)
            if self.S + li in taps:
                out[self.S + li] = x[0]
        return x[0], out

    def gdn_states(self):
        """[(conv (3, cdim) fp16, rec (nv, dk, dv) fp16 x GDN_SV) or None for attention layers]."""
        out = []
        for l, c in zip(self.layers, self.cache):
            if l.is_linear:
                out.append((np.array(c[0][0].astype(mx.float16)),
                            np.array((mx.transpose(c[1][0], (0, 2, 1)) * GDN_SV).astype(mx.float16))))
            else:
                out.append(None)
        return out

    def kv_rows(self, a, b):
        return [None if l.is_linear else (np.array(c.keys[0, :, a:b].astype(mx.float16)),
                                          np.array(c.values[0, :, a:b].astype(mx.float16)))
                for l, c in zip(self.layers, self.cache)]


class PP:
    """Pipelined prefill on a CoreAIQwenBridge model m (the server's engine.model)."""

    def __init__(self, m, hf: Path, S: int = 16, R: int = 512, log=print):
        assert S % 4 == 0
        self.m, self.S, self.R, self.nch, self.log = m, S, R, S // 4, log
        self.ex = ThreadPoolExecutor(1)               # every MLX call on one thread (MLX streams are per thread)
        mx.set_cache_limit(int(float(os.environ.get("PP_CACHE_GB", "1")) * 2**30))   # MLX keeps freed buffers otherwise
        self.g = self.gpu(GPUHalf, hf, S)
        from qwen38_kv_cache import append_rows
        self.append_rows = append_rows
        self.full = list(m.chunks)
        self.taps = list(m.taps)
        self.gtaps = [l for l in self.taps if l >= S]
        assert 31 not in self.gtaps
        self.last = {}

    def gpu(self, f, *a):
        return self.ex.submit(f, *a).result()

    # ---- ANE side ----
    def _ane_block(self, ids, want):
        """One prefill call of chunks 0..nch-1 (m.chunks is the truncated list): (layer-S input rows, ANE tap rows or
        None). Writes the ANE half's KV rows; position advances."""
        m = self.m
        n, p0 = len(ids), m.pos
        TP = m.tp(); entry = f"p{TP}_{m.ctx // 1024}k"
        d = m.pins[TP]
        xw = d["x"][1]; xw[:] = 0; xw[0, :, 0, :n] = m.emb[ids].T
        m._common(d, p0, n, TP)
        so = d["conv_sel_out"][1]; so[:] = 0; so[np.arange(3), n + np.arange(3)] = 1
        d["valid"][1][:] = 0; d["valid"][1][0, :n, 0] = 1
        chunks, _, _ = m._plan(entry)
        chunks.run(); m._flip()
        taps = None
        if want:
            t = {}
            for ch in m.chunks:
                ow = ch["ow"][entry]
                for l in ch["taps"]:
                    t[l] = ow[f"tap{l}"]
            taps = np.concatenate([t[l][0, :, 0, :n].T for l in self.taps if l in t], axis=1)
        for i, ch in enumerate(m.chunks):
            self.append_rows(m.kv[i], ch["ow"][entry], ch["att_j"], p0, n, m.kv_cache_dtype, m.keys_t)
        m.pos += n; m.hi = max(m.hi, m.pos); m._last = entry
        return np.array(m.chunks[-1]["ow"][entry]["y"][0, :, 0, :n].T), taps

    def _ane_history(self, pos):
        """GPU-half state at pos from the ANE buffers (pending rows must be committed)."""
        m, out = self.m, []
        for ci in range(self.nch, len(self.full)):
            ch = self.full[ci]
            for j in range(4):
                if j in ch["gdn_j"]:
                    cw = ch["curw"]
                    out.append(("gdn", conv3_get(cw[f"conv{j}"]), np.array(cw[f"rec{j}"])))
                else:
                    kv = m.kv[ci]
                    k = kv[f"k{j}"][1]
                    k = np.ascontiguousarray(k[:, :, :pos].transpose(0, 2, 1)) if m.keys_t else np.array(k[:, :pos])
                    v = kv[f"v{j}"][1][:, :pos]
                    if f"vs{j}" in kv:
                        v = (v.astype(np.float32) * kv[f"vs{j}"][1][:, :pos, None].astype(np.float32)).astype(np.float16)
                    out.append(("att", k, np.array(v, np.float16)))
        return out

    def _gpu_states_ane(self, st):
        """GPU GDN states -> ANE state dicts for chunks nch.. (snapshot format: conv / rec / pend per DeltaNet layer)."""
        res, it = [], iter(st)
        for ci in range(self.nch, len(self.full)):
            ch, d = self.full[ci], {}
            for j in range(4):
                s = next(it)
                if s is None:
                    continue
                conv = np.zeros_like(ch["curw"][f"conv{j}"]); conv3_set(conv, s[0])
                d[f"conv{j}"], d[f"rec{j}"] = conv, s[1].copy()
                d[f"pend{j}"] = np.zeros_like(ch["curw"][f"pend{j}"])
            res.append(d)
        return res

    # ---- GPU batch (runs on the executor thread) ----
    def _gpu_batch(self, h, want_rows, snap):
        """h (rows, 4096); want_rows: batch-relative (a, b) row slices whose features the drafter wants. Returns (last
        row's final y, [(a, b, GPU tap rows + final y rows)], GPU GDN states if snap)."""
        t0 = time.perf_counter()
        y, taps = self.g.run(h, set(self.gtaps))
        mx.eval(y, *taps.values())
        feats = []
        for a, b in want_rows:
            parts = [np.array(taps[l][a:b]) for l in self.gtaps] + [np.array(y[a:b])]
            feats.append((a, b, np.concatenate(parts, axis=1)))
        st = self.g.gdn_states() if snap else None
        y_last = np.array(y[-1])
        self._gt.append(time.perf_counter() - t0)
        return y_last, feats, st

    # ---- driver ----
    def segment(self, ids, i, L, cuts=(), ingest=None, hybrid=False, on_snap=None):
        """Positions [i, L) of ids from the model state at i (m.pos == i). cuts: [(position, key)] snapshot points."""
        m = self.m
        assert m.pos == i, (m.pos, i)
        m.fit(L)                                       # the entry for the whole prompt first: KV buffers stay put
        t0 = time.perf_counter()
        wants = getattr(ingest, "wants", None) if ingest is not None else None
        logits = None
        if m.pending:                                  # commit pending verify rows: one ANE-only block
            n = min(64, L - i)
            logits = m.prefill_block(ids[i:i + n])
            if ingest is not None and (wants is None or wants(i, n)):
                ingest(m.features_prefill(n), np.arange(i, i + n))
            i += n
            if i >= L:
                return logits
        self.gpu(self.g.load, self._ane_history(i))
        t_hist = time.perf_counter() - t0
        keys = {c: k for c, k in cuts if i < c < L}
        ends = sorted(set(keys) | {L})
        blocks, a = [], i                              # 64-row ANE calls that never cross a cut
        for e in ends:
            while a < e:
                b = min(a + 64, e); blocks.append((a, b)); a = b
        m.chunks = self.full[:self.nch]; m._plans = {}
        self._gt = []
        pend, futs, ane_snap = [], [], {}
        t_ane, y_last = 0.0, None

        def deliver(fut, ane_taps, base, cut):
            """In order: the batch's drafter features (absolute positions), then the snapshot at its end."""
            yl, feats, st = fut.result()
            for (a_, b_, gf) in feats:
                at = ane_taps[(a_ + base, b_ + base)]
                ingest(np.concatenate([at, gf] if hybrid else [at, gf[:, :-4096]], axis=1), np.arange(a_ + base, b_ + base))
            if cut is not None and on_snap is not None:
                on_snap(cut, keys[cut], {"pos": cut, "pending": 0, "ctx": m.ctx,
                                         "states": ane_snap.pop(cut) + self._gpu_states_ane(st)})
            return yl
        try:
            for (a, b) in blocks:
                ta = time.perf_counter()
                want = ingest is not None and (wants is None or bool(wants(a, b - a)))
                h, at = self._ane_block(ids[a:b], want)
                t_ane += time.perf_counter() - ta
                pend.append((a, b, h, at))
                cut = b if b in keys else None
                if cut is not None:
                    ane_snap[b] = [{n: w.copy() for n, w in ch["curw"].items()} for ch in m.chunks]
                if b - pend[0][0] >= self.R or cut is not None or b == L:
                    base = pend[0][0]
                    hb = np.concatenate([p[2] for p in pend]) if len(pend) > 1 else pend[0][2]
                    wr = [(p[0] - base, p[1] - base) for p in pend if p[3] is not None]
                    ane_taps = {(p[0], p[1]): p[3] for p in pend if p[3] is not None}
                    futs.append((self.ex.submit(self._gpu_batch, hb, wr, cut is not None), ane_taps, base, cut))
                    pend = []
                while futs and futs[0][0].done():      # deliver finished batches in order between ANE calls
                    y_last = deliver(*futs.pop(0))
            while futs:
                y_last = deliver(*futs.pop(0))
        finally:
            m.chunks = self.full; m._plans = {}
        t1 = time.perf_counter()
        par = m.par
        for ch in self.full[self.nch:]:
            ch["curw"] = ch["stw"][par]
        self._write_back(i, L)
        self.gpu(self._free)                           # the ANE holds the state now: drop GPU KV + MLX buffer cache
        hx = m.inp["hx"][1]; hx[:] = 0; hx[0, :, 0, 0] = y_last
        m._plan(f"p{m.tp()}_{m.ctx // 1024}k")[1].run()
        m.pending, m.pos, m._nP, m._prefill = 0, L, (L - i) % 64 or 64, True
        m.hi = max(m.hi, L)
        t2 = time.perf_counter()
        self.last = {"tokens": L - i, "hist_s": round(t_hist, 3), "ane_s": round(t_ane, 2), "loop_s": round(t1 - t0, 2),
                     "gpu_busy_s": round(sum(self._gt), 2), "gpu_calls": len(self._gt), "wb_head_s": round(t2 - t1, 3)}
        return np.array(m.logits[0])

    def _write_back(self, i, L):
        m = self.m
        st = self.gpu(self.g.gdn_states)
        kv = self.gpu(self.g.kv_rows, i, L)
        it_s, it_k = iter(st), iter(kv)
        for ci in range(self.nch, len(self.full)):
            ch = self.full[ci]
            for j in range(4):
                s, k = next(it_s), next(it_k)
                if s is not None:
                    cw = ch["curw"]
                    conv3_set(cw[f"conv{j}"], s[0])
                    cw[f"rec{j}"][:] = s[1]
                    cw[f"pend{j}"][:] = 0
                else:
                    self.append_rows(m.kv[ci], {f"k{j}_new": k[0], f"v{j}_new": k[1]}, [j], i, L - i,
                                     m.kv_cache_dtype, m.keys_t)

    def _free(self):
        self.g.reset()
        mx.clear_cache()

    def prefill(self, ids):
        """Whole prompt from a reset model; returns the last token's logits."""
        return self.segment(ids, 0, len(ids))


if __name__ == "__main__":
    H = Path.home(); SRC = MODELS / "qwen3.5-9b"
    BUILD = MODELS / "qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_kvv8"
    os.environ.update(MODEL=str(SRC), SILU="tanh", MLP_SILU="tanh", GDN_SQ="16", GDN_SV="64", MLP_DS="1", MLP_DS_DYN="0",
                      V3_KV_IN="1", V3_PREFILL="0", EMBED_NPY=str(SRC / "embed_tokens_fp16.npy"), RUNTIME="coreai",
                      RESET_CLEAR_KV="1")
    sys.path.insert(0, str(FORGE / "scripts")); sys.path.insert(0, str(REPO / "runtime"))
    import qwen38_server as Srv
    e = Srv.Engine(Srv.parse(["--hf", str(SRC), "--model-dir", str(BUILD), "--ctx", "16384", "--runtime", "coreai",
                              "--kv-cache-dtype", "auto", "--plain"]))
    m = e.model
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(SRC))
    ps = [x["prompt"] if isinstance(x, dict) else x for x in json.load(open(WORK / "ft/prompts.json"))]
    NT = int(os.environ.get("NT", "2000")); ND = int(os.environ.get("ND", "48")); S = int(os.environ.get("S", "16"))
    ids = np.array(tok("\n\n".join(ps))["input_ids"][:NT] + tok("\n\nSummarize the requests above in one paragraph.")["input_ids"])

    def decode(logits, n=ND):
        out = [int(np.argmax(logits))]
        for _ in range(n - 1):
            lg = m.call([out[-1]])[0]; m.accept(1)
            out.append(int(np.argmax(lg)))
        return out

    def forced(logits, toks):
        """teacher-forced logits over toks (the reference continuation)"""
        rows = [logits.astype(np.float32)]
        for t in toks[:-1]:
            rows.append(m.call([t])[0].astype(np.float32)); m.accept(1)
        return np.stack(rows)

    def lsm(x):
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    def compare(name, a, b):
        la, lb = lsm(a), lsm(b)
        kl = (np.exp(la) * (la - lb)).sum(1)
        print(f"  {name}: teacher-forced top-1 agreement {(a.argmax(1) == b.argmax(1)).mean():.3f}  "
              f"KL mean {kl.mean():.4f} max {kl.max():.4f}", flush=True)
    m.reset()
    t0 = time.perf_counter(); lg = m.feed(ids); t_ref = time.perf_counter() - t0
    ref_tok = decode(lg)
    m.reset(); ref_l = forced(m.feed(ids), ref_tok)
    # noise floor: the ANE-only path itself fed differently (first half by 16-row verify calls, rest by prefill)
    m.reset(); h0 = (len(ids) // 2) // 64 * 64 + 5; m.feed(ids[:h0]); alt_l = forced(m.feed(ids[h0:]), ref_tok)
    compare("ANE-only, split feed (noise floor)", ref_l, alt_l)
    pp = PP(m, SRC, S, int(os.environ.get("R", "512")))
    for rep in range(2):
        m.reset(); t0 = time.perf_counter(); lg2 = pp.prefill(ids); t_pp = time.perf_counter() - t0
        pp_tok = decode(lg2)
        agree = next((k for k, (a, b) in enumerate(zip(ref_tok, pp_tok)) if a != b), ND)
        print(f"rep {rep}: tokens {len(ids)}  ANE-only {len(ids)/t_ref:.0f} tok/s  pipelined {len(ids)/t_pp:.0f} tok/s  "
              f"greedy agree {agree}/{ND}  {pp.last}", flush=True)
    m.reset(); compare("pipelined", ref_l, forced(pp.prefill(ids), ref_tok))
    # continuation: ANE-only prefix ending with pending verify rows, then a pipelined segment (history load path)
    m.reset(); m.feed(ids[:h0]); print(f"  continuation from {h0}: pending {m.pending}")
    compare("pipelined continuation", ref_l, forced(pp.segment(ids, h0, len(ids)), ref_tok))
    print(f"  {pp.last}")
    print("REF:", repr(tok.decode(ref_tok))); print("PP: ", repr(tok.decode(pp_tok)))
    print("CHECK_DONE")
