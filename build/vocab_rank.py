"""Token ranking for the MTP draft head subset: frequency over local text (generated dumps, quality prompts and
answers, long prompts, speed-bench prompts), then the rest by id (BPE merge order). -> $Q9_WORK/vocab_rank.npy"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import glob, json
from collections import Counter
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
H = Path.home(); tok = AutoTokenizer.from_pretrained(str(MODELS / "qwen3.5-9b"))
V = tok.vocab_size if hasattr(tok, "vocab_size") else len(tok)
V = max(V, len(tok))
cnt = Counter()
for f in glob.glob(str(WORK / "dump_all/*.npz")):
    z = np.load(f); cnt.update(z["gen"].astype(int).tolist()); cnt.update(z["ids"].astype(int).ravel().tolist())
for q in glob.glob(str(WORK / "quality/q9_*.jsonl")):
    for l in open(q):
        r = json.loads(l)
        for k in ("prompt", "response", "output", "text", "completion"):
            if isinstance(r.get(k), str):
                cnt.update(tok.encode(r[k], add_special_tokens=False))
for p in json.load(open(WORK / "long_prompts.json")).values() if isinstance(json.load(open(WORK / "long_prompts.json")), dict) else json.load(open(WORK / "long_prompts.json")):
    cnt.update(tok.encode(p if isinstance(p, str) else json.dumps(p, ensure_ascii=False), add_special_tokens=False))
seen = [t for t, _ in cnt.most_common() if t < V]
s = set(seen)
rank = np.array(seen + [t for t in range(V) if t not in s], np.int64)
np.save(WORK / "vocab_rank.npy", rank)
print("vocab", V, "seen", len(seen), "tokens counted", sum(cnt.values()))
