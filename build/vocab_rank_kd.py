"""Head-subset token ranking from the exact ANE teacher (results 3.36): tokens that are the teacher's argmax at least
MIN_COUNT times over the KD training rows (kd_feats.py shards; hold-out rows i % HOLD_MOD == 0 excluded, as in
kd_train.py), by count (ties by id), then every other token in the order of the previous ranking (vocab_rank.py).
    python vocab_rank_kd.py <old vocab_rank.npy> <out.npy> <feats dir>[:<feats dir>...]   env MIN_COUNT=2 HOLD_MOD=100"""
import glob, json, os, sys
import numpy as np

old, out, dirs = sys.argv[1], sys.argv[2], sys.argv[3].split(":")
MIN, HOLD = int(os.environ.get("MIN_COUNT", "2")), int(os.environ.get("HOLD_MOD", "100"))
prev = np.load(old).astype(np.int64)
cnt = np.zeros(int(prev.max()) + 1, np.int64)
for d in dirs:
    for mf in sorted(glob.glob(f"{d}/shard_*.meta.json")):
        tk = np.load(mf[:-len(".meta.json")] + ".tk_id.npy", mmap_mode="r")
        for m in json.load(open(mf)):
            if HOLD and m["i"] % HOLD == 0:
                continue
            a = m["toff"]
            cnt += np.bincount(np.asarray(tk[a:a + m["n"] - m["np"], 0]).astype(np.int64), minlength=len(cnt))[:len(cnt)]
top = np.nonzero(cnt >= MIN)[0]
top = top[np.lexsort((top, -cnt[top]))]
rest = prev[~np.isin(prev, top)]
rank = np.concatenate([top, rest]).astype(prev.dtype)
assert len(rank) == len(prev) and len(np.unique(rank)) == len(rank)
np.save(out, rank)
print(f"{len(top)} teacher-argmax tokens (count >= {MIN}) first, {len(rest)} from {old}; -> {out}")
