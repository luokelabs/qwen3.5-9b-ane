"""DFlash (v1, block 16) + the checkpoint's MTP head, picked per cycle (q9 patch; server env HY_MTP=<mtp package>).

Both drafters are kept current: every committed target row goes to DFlash (tap features, flushed into its ring as
usual) and to MTP (the last chunk's residual y, queued; MTP processes its queue lazily at its next propose, at most
the last HY_MTP_W rows). Per cycle the drafter with the higher EMA of tokens per ms (accepted + 1 over the whole
cycle time, measured propose to propose) drafts; the other one is probed every HY_PROBE cycles. Per request (a
propose that does not continue the previous cycle) the estimates restart: DFlash first, then one MTP probe.
Greedy output does not depend on the drafter (the target verifies), so any switching error costs speed only.

Server compatibility: slot_pos is DFlash's ring positions followed by MTP's; ring is DFlash's layers followed by
MTP's (kc, vc), so snapshots and the timeline stash cover both rings; pending is DFlash's queue. A restore (pending
set) clears MTP's queue and hides MTP ring rows at or past the restored position."""
from __future__ import annotations
import os
import time
import numpy as np


class HybridDrafter:
    def __init__(self, df, mt, target, log=print):
        self.df, self.mt, self.m, self.log = df, mt, target, log
        self.T, self.W, self.R, self.K = df.T, df.W, df.R, df.K
        self.d8 = getattr(df, "d8", None)
        self.mtp_w = int(os.environ.get("HY_MTP_W", "2048"))
        self.probe = int(os.environ.get("HY_PROBE", "24"))
        self.alpha = float(os.environ.get("HY_EMA", "0.3"))
        self.force = os.environ.get("HY_FORCE", "")       # "df" / "mtp": always that drafter (A/B tests)
        orig = target.features
        y = lambda n: target.chunks[-1]["ow"][target._last]["y"][0, :, 0, :n].T  # noqa: E731
        self.nf = None

        def feats(n):
            a = orig(n)
            self.nf = a.shape[1]
            return np.concatenate([a, y(n)], axis=1)
        target.features = feats
        target.features_prefill = feats
        self._new_request()
        log(f"hybrid drafter: DFlash T{df.T} + MTP (window {self.mtp_w}, probe every {self.probe})")

    # ---- state shared with the server's snapshot / stash code ----
    @property
    def slot_pos(self):
        return np.concatenate([self.df.slot_pos, self.mt.slot_pos])

    @slot_pos.setter
    def slot_pos(self, v):
        n = len(self.df.slot_pos)
        self.df.slot_pos = np.asarray(v[:n]).copy()
        self.mt.slot_pos = np.asarray(v[n:]).copy()

    @property
    def pending(self):
        return self.df.pending

    @pending.setter
    def pending(self, v):   # only on restore / swap-in: MTP's queue may hold an abandoned continuation
        self.df.pending = v
        r = self.m.pos
        self.mt.pending = []
        self.mt.slot_pos[self.mt.slot_pos >= r] = -1
        self.mt._last_nd = None
        self._new_request()

    @property
    def ring(self):
        return list(self.df.ring) + [(self.mt.kc, self.mt.vc)]

    def reset(self):
        self.df.reset()
        self.mt.reset()
        self._new_request()

    # ---- context ----
    def note_tokens(self, p0, ids):
        self.mt.note_tokens(p0, ids)

    def add_context(self, feats, positions):
        feats, positions = np.asarray(feats), np.asarray(positions)
        nf = self.nf
        self.df.add_context(feats[:, :nf], positions)
        self.mt.add_context(feats[:, nf:], positions)
        if len(self.mt.pending) > self.mtp_w:
            self.mt.pending = self.mt.pending[-self.mtp_w:]
        if self._cur is not None and self._p0 is not None and len(positions) <= self.T and int(positions[0]) == self._p0:
            self._rows, self._p0 = len(positions), None      # the cycle's outcome: committed rows = accepted + 1
        else:
            self._boundary = True                            # prefill / other feeding: a new request follows

    # ---- choice ----
    def _new_request(self):
        self.ema = {"df": None, "mtp": None}     # tokens per ms
        self.stats = {"df": 0, "mtp": 0, "mtp_fail": 0}
        self.since = {"df": 0, "mtp": 0}
        self.k_df, self.n_df = 0.0, 0
        self._cur, self._t0, self._rows, self._p0, self._boundary = None, None, 0, None, False

    def _close_cycle(self, now):
        c = self._cur
        if c is None or self._rows <= 0:
            return
        if c == "df":
            a = float(os.environ.get("HY_KEMA", "0.25"))
            acc = self._rows - 1
            self.k_df = acc if self.n_df == 0 else (1 - a) * self.k_df + a * acc
            self.n_df += 1
        v = self._rows / max(1e-3, 1e3 * (now - self._t0))
        e = self.ema[c]
        self.ema[c] = v if e is None else (1 - self.alpha) * e + self.alpha * v

    def _choose(self):
        if self.force in ("df", "mtp"):
            return self.force
        if os.environ.get("HY_POLICY", "rule") == "rule":
            # DFlash's own acceptance decides: an EMA of accepted drafts over DFlash cycles only (after HY_WARM
            # DFlash cycles); below HY_THR -> MTP, with one DFlash probe cycle every HY_PROBE MTP cycles
            if self.n_df < int(os.environ.get("HY_WARM", "4")):
                return "df"
            if self.k_df >= float(os.environ.get("HY_THR", "1.2")):
                return "df"
            return "df" if self.since["df"] >= self.probe else "mtp"
        e = self.ema
        if e["df"] is None:
            return "df"
        if e["mtp"] is None:
            return "mtp"
        best = "df" if e["df"] >= e["mtp"] else "mtp"
        other = "mtp" if best == "df" else "df"
        return other if self.since[other] >= self.probe else best

    def propose(self, anchor, p0, rows8=False):
        now = time.perf_counter()
        if self._boundary:   # not a continuation of the last cycle: a new request, estimates restart
            self._new_request()
        else:
            self._close_cycle(now)
        c = self._choose()
        self.since[c] = 0
        self.since["mtp" if c == "df" else "df"] += 1
        drafts = None
        if c == "mtp":
            try:
                drafts = [int(t) for t in self.mt.propose(anchor, p0)[0]]
            except AssertionError:   # queue not contiguous (e.g. after a restore): fall back, start MTP afresh
                self.stats["mtp_fail"] += 1
                self.mt.pending, self.mt._last_nd = [], None
                c = "df"
            # MTP's own queue is consumed; DFlash's queue (<= R rows) goes with its next draft call as usual
        if c == "df":
            drafts = [int(t) for t in self.df.propose(anchor, p0, rows8=rows8)[0]] if self.d8 is not None \
                else [int(t) for t in self.df.propose(anchor, p0)[0]]
        self.stats[c] += 1
        self._cur, self._t0, self._rows, self._p0 = c, now, 0, p0
        return drafts, {"drafter": c}

    def summary(self):
        e = {k: (None if v is None else round(v * 1e3, 1)) for k, v in self.ema.items()}
        return f"hybrid cycles df {self.stats['df']} mtp {self.stats['mtp']} (fail {self.stats['mtp_fail']}); tok/s est {e}"
