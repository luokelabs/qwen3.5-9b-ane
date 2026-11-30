"""Host side of the Qwen3.5-9B DFlash (v1) drafter package (dflash_coreai_build.py): the drafter API the forge server
uses (reset / add_context / propose, slot_pos / pending for snapshots). Host-owned ring kc<i> / vc<i> (8, W, 128) bound
as inputs of draft; each call returns the K / V of its new context rows, written into slot = position % W afterwards.
propose returns the 7 argmax drafts of rows 1..7 (subset head ids mapped back to the vocabulary)."""
from __future__ import annotations
import json, os, shutil, sys
from pathlib import Path
import numpy as np

f16 = np.float16
NEG = -1e4


def rope_cos_sin(pos, dim, theta):
    inv = 1.0 / theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    f = np.asarray(pos, np.float64)[:, None] * inv[None]
    ang = np.concatenate([f, f], -1)
    return np.cos(ang).astype(f16), np.sin(ang).astype(f16)


class DFlashDrafter:
    def __init__(self, pkg, target, log=print):
        sys.path.insert(0, os.environ["COREAI_BRIDGE_DIR"])
        import coreai_bridge as B
        pkg = Path(pkg)
        meta = json.loads(pkg.with_suffix(".json").read_text())
        self.W, self.T, self.R, self.RP = meta["W"], meta["T"], meta["R"], meta["RP"]
        self.K = self.T - 1
        self.feat_scale, self.theta = meta["feat_scale"], meta["rope_theta"]
        self.head_ids = np.load(pkg.parent / meta["head_ids"])
        assert list(target.taps) == list(meta["taps"]), (target.taps, meta["taps"])
        for attempt in range(3):   # nilError = stale coreai-cache entry: evict ours, reload
            try:
                self.model = B.Model(pkg, compute="ane")
                fd, fc = self.model.function("draft"), self.model.function("ctx64")
                break
            except B.BridgeError as e:
                ent = next(iter(sorted(Path.home().glob("Library/Caches/coreai-cache/*/python/" + (pkg / "main.hash").read_bytes().hex()))), Path("/nonexistent"))
                log(f"[dflash] load failed ({e}); evicting {ent.name[:12]} and retrying")
                if attempt == 2:
                    raise
                shutil.rmtree(ent, ignore_errors=True)
        self.din = {n: fd.buffer("input", n) for n in fd.input_names}
        self.dout = {n: fd.buffer("output", n) for n in fd.output_names}
        self.cin = {n: fc.buffer("input", n) for n in fc.input_names}
        self.cout = {n: fc.buffer("output", n) for n in fc.output_names}
        self.draft_plan = B.Plan([fd.bind(self.din, self.dout)])
        self.d8 = None   # q9 patch: a T=16 package's 8-row draft entry, sharing the ring / context inputs
        fnames = getattr(self.model, "function_names", ["draft8"])
        if self.T > 8 and "draft8" in (fnames() if callable(fnames) else fnames):
            try:
                f8 = self.model.function("draft8")
                shared = ("feat", "ctx_cos", "ctx_sin") + tuple(n for n in self.din if n[:2] in ("kc", "vc"))
                din8 = {n: (self.din[n] if n in shared else f8.buffer("input", n)) for n in f8.input_names}
                dout8 = {n: f8.buffer("output", n) for n in f8.output_names}
                self.d8 = (din8, dout8, B.Plan([f8.bind(din8, dout8)]))
            except Exception as e:  # noqa: BLE001  older T=16 packages have no draft8
                log(f"[dflash] no draft8 entry ({str(e)[:60]})")
        self.ctx_plan = B.Plan([fc.bind(self.cin, self.cout)])
        self.L = sum(1 for n in self.din if n.startswith("kc"))
        self.ring = [(self.din[f"kc{i}"].np, self.din[f"vc{i}"].np) for i in range(self.L)]
        self.emb = target.emb
        self.stats = dict(calls=0, ctx_calls=0)
        self.reset()
        log(f"DFlash drafter {pkg.name}: W {self.W}, T {self.T}, head {len(self.head_ids)} rows, {self.L} layers")

    def reset(self):
        for k, v in self.ring:
            k[:] = 0
            v[:] = 0
        self.slot_pos = np.full(self.W, -1, np.int64)
        self.pending = []

    def _fill(self, ins, rows, n):
        feat = ins["feat"].np
        feat[:] = 0
        pos = np.zeros(n, np.int64)
        if rows:
            F = np.stack([f for f, _ in rows]).astype(np.float32) * self.feat_scale   # (m, NF)
            feat[0, :, 0, :len(rows)] = F.T.astype(f16)
            pos[:len(rows)] = [p for _, p in rows]
        cos, sin = rope_cos_sin(pos, 128, self.theta)
        ins["ctx_cos"].np[:] = cos
        ins["ctx_sin"].np[:] = sin

    def _commit(self, outs, rows):
        if not rows:
            return
        n = len(rows)
        pos = np.array([p for _, p in rows])
        s = pos % self.W
        for i, (k, v) in enumerate(self.ring):
            k[:, s] = outs[f"k_new{i}"].np[:, :n]
            v[:, s] = outs[f"v_new{i}"].np[:, :n]
        self.slot_pos[s] = pos

    def add_context(self, feats, positions):
        """Queue committed target features; flushed in RP-row calls, the last <= R go with the next draft call."""
        self.pending += list(zip(np.asarray(feats, f16), [int(p) for p in positions]))
        while len(self.pending) > self.R:
            n = min(self.RP, len(self.pending) - self.R)
            rows, self.pending = self.pending[:n], self.pending[n:]
            self._fill(self.cin, rows, self.RP)
            self.ctx_plan.run()
            self.stats["ctx_calls"] += 1
            self._commit(self.cout, rows)

    def propose(self, anchor, p0, rows8=False):
        """rows8: use the 8-row entry (7 drafts) of a T=16 package."""
        T, W, R = self.T, self.W, self.R
        din, dout, plan = self.din, self.dout, self.draft_plan
        if rows8 and self.d8 is not None:
            T = 8
            din, dout, plan = self.d8
        rows, self.pending = self.pending, []
        assert len(rows) <= R, len(rows)
        self._fill(din, rows, R)
        qpos = np.arange(p0, p0 + T)
        cos, sin = rope_cos_sin(qpos, 128, self.theta)
        din["q_cos"].np[:] = cos
        din["q_sin"].np[:] = sin
        mask = np.full((T, W + R + T), NEG, f16)
        mask[:, :W][:, self.slot_pos >= 0] = 0          # ring rows: all within the drafter windows (W <= 4096)
        mask[:, W:W + len(rows)] = 0
        mask[:, W + R:] = 0
        din["mask"].np[:] = mask
        din["anchor"].np[:] = np.asarray(self.emb[anchor], f16).reshape(1, -1, 1, 1)
        plan.run()
        self.stats["calls"] += 1
        self._commit(dout, rows)
        lg = dout["logits"].np                       # (T - 1, HEAD_N)
        d = self.head_ids[np.argmax(lg, axis=1)]
        return [int(t) for t in d], None
