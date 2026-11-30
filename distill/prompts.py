"""Distillation prompts from open instruction sets: zh / en prose / code, deduplicated, shuffled.
    python prompts.py <out.jsonl>   env N_ZH N_EN N_CODE (targets per source group)"""
import json, os, random, sys, hashlib
from datasets import load_dataset
out = sys.argv[1]
N = {"zh": int(os.environ.get("N_ZH", "24000")), "en": int(os.environ.get("N_EN", "10000")),
     "code": int(os.environ.get("N_CODE", "6000"))}
# (group, dataset, split, how to turn a row into a prompt)
SRC = [
    ("zh", "silk-road/alpaca-data-gpt4-chinese", "train", lambda r: (r.get("instruction_zh") or r.get("instruction", ""), r.get("input_zh") or r.get("input", ""))),
    ("zh", "shibing624/alpaca-zh", "train", lambda r: (r.get("instruction", ""), r.get("input", ""))),
    ("zh", "BelleGroup/train_0.5M_CN", "train", lambda r: (r.get("instruction", ""), r.get("input", ""))),
    ("en", "HuggingFaceH4/no_robots", "train", lambda r: (r.get("prompt", ""), "")),
    ("en", "vicgalle/alpaca-gpt4", "train", lambda r: (r.get("instruction", ""), r.get("input", ""))),
    ("code", "iamtarun/python_code_instructions_18k_alpaca", "train", lambda r: (r.get("instruction", ""), r.get("input", ""))),
]
rng = random.Random(0)
pools = {g: [] for g in N}
seen = set()
for g, name, split, f in SRC:
    try:
        ds = load_dataset(name, split=split)
    except Exception as e:  # noqa: BLE001
        print(f"SKIP {name}: {str(e)[:120]}", flush=True); continue
    n0 = len(pools[g])
    for r in ds:
        ins, inp = f(r)
        ins, inp = (ins or "").strip(), (inp or "").strip()
        if not ins:
            continue
        p = ins if not inp else f"{ins}\n\n{inp}"
        if not (8 <= len(p) <= 3000):
            continue
        h = hashlib.sha1(p.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h); pools[g].append({"prompt": p, "src": name, "group": g})
    print(f"{name}: {len(ds)} rows -> {len(pools[g]) - n0} prompts", flush=True)
rows = []
for g, n in N.items():
    rng.shuffle(pools[g]); rows += pools[g][:n]
    print(f"group {g}: {min(n, len(pools[g]))} of {len(pools[g])}")
rng.shuffle(rows)
with open(out, "w") as fo:
    for i, r in enumerate(rows):
        fo.write(json.dumps(dict(r, i=i), ensure_ascii=False) + "\n")
print("PROMPTS_DONE", len(rows))
