"""Teacher answers: 4-bit Qwen3.5-9B (MLX; for KD round 2: the ANE-equivalent qt_model) greedy, thinking off, max MAXTOK tokens, batches of BS prompts sorted by length.
Resumable (skips ids already in the output).  python gen.py <prompts.jsonl> <corpus.jsonl>   env BS MAXTOK LIMIT"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate
src, out = sys.argv[1], sys.argv[2]
BS, MAXTOK, LIMIT = int(os.environ.get("BS", "64")), int(os.environ.get("MAXTOK", "384")), int(os.environ.get("LIMIT", "0"))
model, tok = load(os.path.expanduser("" + os.environ.get("GEN_MODEL", f"{MODELS}/qwen3.5-9b-mlx-4bit") + ""))
rows = [json.loads(l) for l in open(src)]
if LIMIT:
    rows = rows[:LIMIT]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["i"] for l in open(out)}
todo = [r for r in rows if r["i"] not in done]
def render(p):
    return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False)
for r in todo:
    r["ids"] = render(r["prompt"])
todo.sort(key=lambda r: len(r["ids"]))
print(f"todo {len(todo)} (done {len(done)})", flush=True)
t0, ntok = time.time(), 0
with open(out, "a") as fo:
    for b in range(0, len(todo), BS):
        batch = todo[b:b + BS]
        res = batch_generate(model, tok, [r["ids"] for r in batch], max_tokens=MAXTOK, return_token_ids=True)
        for r, ids in zip(batch, res.token_ids):
            ntok += len(ids)
            fo.write(json.dumps({"i": r["i"], "group": r["group"], "src": r["src"], "prompt": r["prompt"],
                                 "prompt_ids": r["ids"], "answer_ids": ids, "text": tok.decode(ids)}, ensure_ascii=False) + "\n")
        fo.flush()
        dt = time.time() - t0
        print(f"{b + len(batch)}/{len(todo)}  {ntok} tok  {ntok / dt:.0f} tok/s  {dt:.0f}s", flush=True)
        mx.clear_cache()
print("GEN_DONE", flush=True)
