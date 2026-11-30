"""Qwen3.5 MTP drafter on the ANE (mtp_coreai_build.py package) for qwen38_server.py's speculative loop.
API of the DFlash2 drafter (reset / add_context / propose / slot_pos / pending / W / R) plus note_tokens(p0, ids): the
MTP's step-1 row for target position j needs the token at j + 1, which the drafter tracks itself.
- add_context(feats, positions): feats are the target's last-chunk residual rows y (the target model's features()
  is pointed at y by attach()); queued until the next propose.
- propose(anchor, p): anchor = the token at position p (not yet in the target). Step 1 runs over the queued rows
  (j -> MTP position j + 1, inputs emb(tok[j + 1]) and final_norm(y_j)): older rows through ctx64 (K / V only), the last
  <= 8 through draft, whose last row gives draft 1. Steps 2..K chain one row each (emb(previous draft), previous hid) at
  positions p + 1 ... Every row's K / V goes into the ring (slot = position % W); chained (speculative) rows are hidden
  again at the start of the next propose and overwritten by the committed rows.
Drafts use the target's head_T8 (bound to this package's hx output): one plan run per step = MTP layer + head."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

f16 = np.float16
NEG = -1e4


class MTPDrafter:
    def __init__(self, pkg, target, model_dir, k=4, log=print):
        sys.path.insert(0, os.environ["COREAI_BRIDGE_DIR"])
        import coreai_bridge as B
        from safetensors import safe_open
        pkg = Path(pkg)
        meta = json.loads(pkg.with_suffix(".json").read_text())
        self.W, self.T, self.RP, self.rot = meta["W"], meta["T"], meta["RP"], meta["rot"]
        self.R = self.T            # DraftIngestWindows keeps rows within W + R of a cut
        self.K = int(k)
        self.m = target
        self.head_ids = None
        sub = bool(meta.get("head_n")) and os.environ.get("MTP_FULL_HEAD", "0") != "1"   # vocabulary-subset head in the package
        for attempt in range(3):   # nilError = stale coreai-cache entry (programs purged, e.g. low disk): evict ours, reload
            try:
                self.model = B.Model(pkg, compute="ane")
                fd = self.model.function("draft_s" if sub else "draft")
                fc = self.model.function("ctx64")
                break
            except B.BridgeError as e:
                ent = next(iter(sorted(Path.home().glob("Library/Caches/coreai-cache/*/python/" + (pkg / "main.hash").read_bytes().hex()))), Path("/nonexistent"))
                log(f"[mtp] load failed ({e}); evicting {ent.name[:12]} and retrying")
                if attempt == 2: raise
                import shutil; shutil.rmtree(ent, ignore_errors=True)
        if sub:
            self.head_ids = np.load(pkg.parent / meta["head_ids"])
        self.din = {n: fd.buffer("input", n) for n in fd.input_names}
        self.dout = {n: fd.buffer("output", n) for n in fd.output_names}
        self.cin = {n: fc.buffer("input", n) for n in fc.input_names}
        self.cout = {n: fc.buffer("output", n) for n in fc.output_names}
        # the ring is the draft entry's own kc / vc input buffers (host-written, read by the next call)
        self.kc, self.vc = self.din["kc"].np, self.din["vc"].np
        if self.head_ids is not None:
            self.hlog = self.dout["logits"]
            self.draft_plan = B.Plan([fd.bind(self.din, self.dout)])
        else:
            head = target.head
            self.hlog = head.buffer("output", "logits")
            self.draft_plan = B.Plan([fd.bind(self.din, self.dout), head.bind({"x": self.dout["hx"]}, {"logits": self.hlog})])
        self.ctx_plan = B.Plan([fc.bind(self.cin, self.cout)])
        cfg = json.loads((Path(model_dir) / "config.json").read_text())["text_config"]
        theta = cfg["rope_parameters"]["rope_theta"]
        self.inv = 1.0 / theta ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot)
        self.eps = cfg["rms_norm_eps"]
        idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
        k_ = "model.language_model.norm.weight"
        with safe_open(str(Path(model_dir) / idx[k_]), "pt") as f:   # BF16: read through torch
            self.gfin = 1.0 + f.get_tensor(k_).float().numpy()
        self.emb = target.emb
        self.tok = np.zeros(1 << 20, np.int64)  # token at each position (grown on demand)
        self.stats = {"ctx_calls": 0, "draft_calls": 0, "k_hist": [0] * (self.K + 1)}
        # adaptive k (MTP_ADAPT=1): per cycle pick k in 1..K maximizing expected tokens per ms, with a geometric
        # acceptance model (rate a, EMA of accepted / rejected drafts) and EMA timings of one draft step and of the
        # rest of the cycle (verify + sampling + host, measured between proposes)
        self.adapt = os.environ.get("MTP_ADAPT", "0") == "1"
        self.decay = float(os.environ.get("MTP_ADAPT_DECAY", "0.85"))
        self.ema_acc, self.ema_rej = 7.0, 2.0          # prior a ~ 0.78
        self.step_ms, self.rest_ms = 6.5, 37.0
        self._last_nd, self._t_end = None, None
        self.reset()
        log(f"MTP drafter: {pkg.name} (W {self.W}, {self.K} drafts per cycle{', adaptive' if self.adapt else ''}, "
            + (f"subset head {len(self.head_ids)} rows)" if self.head_ids is not None else "head shared with the target)"))

    # ---- target hookup ----
    def attach(self):
        """Point the target's features() at the last chunk's residual rows y (what the MTP reads)."""
        m = self.m
        y = lambda n: np.array(m.chunks[-1]["ow"][m._last]["y"][0, :, 0, :n].T)  # noqa: E731
        m.features = y
        m.features_prefill = y

    def reset(self):
        self.kc[:] = 0
        self.vc[:] = 0
        self.slot_pos = np.full(self.W, -1, np.int64)
        self.pending = []   # (y row fp16 (hidden,), position)
        self._last_nd, self._t_end = None, None

    def note_tokens(self, p0, ids):
        ids = np.asarray(ids, np.int64)
        need = p0 + len(ids)
        if need > len(self.tok):
            self.tok = np.concatenate([self.tok, np.zeros(max(need, 2 * len(self.tok)) - len(self.tok), np.int64)])
        self.tok[p0:need] = ids

    def add_context(self, feats, positions):
        self.pending += list(zip(np.asarray(feats, f16), [int(p) for p in positions]))

    # ---- helpers ----
    def _cs(self, pos):
        f = np.outer(np.asarray(pos, np.float64), self.inv)
        f = np.concatenate([f, f], -1)
        return np.cos(f).astype(f16), np.sin(f).astype(f16)

    def _hnorm(self, y):
        y = np.asarray(y, np.float32)
        return y / np.sqrt((y * y).mean(-1, keepdims=True) + self.eps) * self.gfin

    def _fill(self, ins, e, h, pos, rows):
        ins["e"].np[:] = 0
        ins["h"].np[:] = 0
        n = len(pos)
        ins["e"].np[0, :, 0, :n] = np.asarray(e, f16).T
        ins["h"].np[0, :, 0, :n] = np.asarray(h, f16).T
        c, s = self._cs(list(pos) + [pos[-1]] * (rows - n))
        ins["cos"].np[:] = c
        ins["sin"].np[:] = s

    def _commit(self, outs, pos):
        for j, p in enumerate(pos):
            s = p % self.W
            self.kc[:, s] = outs["k_new"].np[:, j]
            self.vc[:, s] = outs["v_new"].np[:, j]
            self.slot_pos[s] = p

    def _mask(self, qpos):
        T, W = self.T, self.W
        qpos = np.asarray(qpos, np.int64)
        mask = np.full((T, W + T), NEG, np.float32)
        n = len(qpos)
        sp = self.slot_pos[None]
        vis = (sp >= 0) & (sp < qpos[:, None]) & (qpos[:, None] - sp < W)
        mask[:n, :W][vis] = 0
        blk = np.tril(np.ones((n, n), bool))
        mask[:n, W:W + n][blk] = 0
        mask[n:, W] = 0     # padding rows: see something (output ignored), no NaN
        return mask.astype(f16)

    def _draft_call(self, e, h, qpos, kpos):
        """One draft-entry call over len(qpos) <= 8 rows; K / V committed at kpos. Returns (argmax of last row, its hid)."""
        n = len(qpos)
        t0 = time.perf_counter()
        self._fill(self.din, e, h, qpos, self.T)
        self.din["mask"].np[:] = self._mask(qpos)
        self.draft_plan.run()
        # every draft call updates the step-time EMA (also at k = 1, so one slow call cannot pin k at 1); one outlier
        # counts at most 4x the current estimate
        g = self.decay
        self.step_ms = g * self.step_ms + (1 - g) * min(1e3 * (time.perf_counter() - t0), 4 * self.step_ms + 1)
        self.stats["draft_calls"] += 1
        self._commit(self.dout, kpos)
        d = int(np.argmax(self.hlog.np[n - 1]))
        if self.head_ids is not None:
            d = int(self.head_ids[d])
        return d, np.array(self.dout["hid"].np[0, :, 0, n - 1])

    # ---- adaptive k ----
    def _observe(self, n_rows, t0):
        """The previous cycle's outcome: its committed rows are anchor + accepted drafts (n_rows = accepted + 1)."""
        nd, self._last_nd = self._last_nd, None
        if nd is None or n_rows - 1 > nd:
            return
        acc = n_rows - 1
        g = self.decay
        self.ema_acc = g * self.ema_acc + acc
        self.ema_rej = g * self.ema_rej + (1 if acc < nd else 0)
        if self._t_end is not None:
            self.rest_ms = g * self.rest_ms + (1 - g) * min(1e3 * (t0 - self._t_end), 2 * self.rest_ms + 1)

    def choose_k(self):
        if not self.adapt:
            return self.K
        a = min(0.98, self.ema_acc / max(1e-6, self.ema_acc + self.ema_rej))
        best, kb = -1.0, 1
        for k in range(1, self.K + 1):
            tau = (1 - a ** (k + 1)) / (1 - a)
            v = tau / (self.rest_ms + k * self.step_ms)
            if v > best:
                best, kb = v, k
        return kb

    # ---- drafting ----
    def propose(self, anchor, p, top_k=None):
        t0 = time.perf_counter()
        self.note_tokens(p, [anchor])
        rows, self.pending = self.pending, []
        if not rows:
            return [], {}
        self._observe(len(rows), t0)
        K = self.choose_k()
        self.stats["k_hist"][K] += 1
        j0 = rows[0][1]
        self.slot_pos[self.slot_pos >= j0 + 1] = -1     # last cycle's speculative rows (and anything past them)
        rows = [r for r in rows if r[1] >= rows[-1][1] - self.W]
        ys = np.stack([r[0] for r in rows])
        js = np.array([r[1] for r in rows], np.int64)
        assert js[-1] == p - 1 and np.all(np.diff(js) == 1), (js[:3], js[-3:], p)
        hs = self._hnorm(ys)
        es = self.emb[self.tok[js + 1]]
        n_old = max(0, len(js) - self.T)
        for a in range(0, n_old, self.RP):     # K / V of the older rows (no attention needed)
            b = min(a + self.RP, n_old)
            self._fill(self.cin, es[a:b], hs[a:b], js[a:b] + 1, self.RP)
            self.ctx_plan.run()
            self.stats["ctx_calls"] += 1
            self._commit(self.cout, js[a:b] + 1)
        q = js[n_old:] + 1
        d, hid = self._draft_call(es[n_old:], hs[n_old:], q, q)
        drafts = [d]
        for s in range(2, K + 1):
            pos = p - 1 + s
            d, hid = self._draft_call(self.emb[[drafts[-1]]], hid[None], [pos], [pos])
            drafts.append(d)
        self._last_nd, self._t_end = K, time.perf_counter()
        return drafts, {}
