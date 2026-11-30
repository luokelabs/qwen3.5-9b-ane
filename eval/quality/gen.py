"""Generate answers for the quality pilot from any OpenAI-compatible chat server.

Fixed sample (seed 0, chosen before seeing any output): 64 IFEval prompts, 32 HumanEval+ problems,
64 CMMLU questions (one per subject, 64 random subjects). Greedy, thinking off. Resumable: items already
in --out are skipped.

    python gen.py --url http://127.0.0.1:8765/v1 --model qwen38-27b-ane --out ane.jsonl
"""
import argparse, csv, io, json, os, random, time, urllib.request, zipfile
from pathlib import Path

DATA = Path(os.environ.get("Q9_WORK", "~/q9-work")).expanduser() / "data"
SEED = 0


def items():
    rng = random.Random(SEED)
    out = []
    ife = [json.loads(l) for l in open(DATA / "ifeval/ifeval_input_data.jsonl")]
    for d in rng.sample(ife, 64):
        out.append({"id": f"ifeval/{d['key']}", "task": "ifeval", "prompt": d["prompt"], "max_tokens": 1280, "doc": d})

    from evalplus.data import get_human_eval_plus
    he = get_human_eval_plus()
    for tid in rng.sample(sorted(he), 32):
        p = he[tid]
        msg = ("Complete the following Python function. Reply with the complete function (including the signature "
               "and any imports) in a single ```python code block.\n\n```python\n" + p["prompt"] + "```")
        out.append({"id": f"humaneval/{tid}", "task": "humaneval", "prompt": msg, "max_tokens": 1024,
                    "doc": {"task_id": tid, "entry_point": p["entry_point"], "prompt": p["prompt"]}})

    z = zipfile.ZipFile(DATA / "cmmlu/cmmlu_v1_0_1.zip")
    subjects = sorted(n for n in z.namelist() if n.startswith("test/") and n.endswith(".csv"))
    for name in rng.sample(subjects, 64):
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8")))
        r = rng.choice(rows)
        q = (f"以下是关于{Path(name).stem}的单项选择题,请直接给出正确答案的选项字母,不要解释。\n\n{r['Question']}\n"
             f"A. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n答案:")
        out.append({"id": f"cmmlu/{Path(name).stem}/{r['']}", "task": "cmmlu", "prompt": q, "max_tokens": 16,
                    "doc": {"answer": r["Answer"], "subject": Path(name).stem}})
    return out


def chat(url, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    c = d["choices"][0]
    return {"text": c["message"].get("content") or "", "finish_reason": c.get("finish_reason"),
            "usage": d.get("usage"), "seconds": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", action="store_true", help="only write the sample ids")
    a = ap.parse_args()
    its = items()
    if a.list:
        a.out.write_text("\n".join(i["id"] for i in its) + "\n")
        raise SystemExit(f"{len(its)} ids -> {a.out}")
    done = set()
    if a.out.exists():
        done = {json.loads(l)["id"] for l in open(a.out)}
    with open(a.out, "a") as f:
        for n, it in enumerate(its, 1):
            if it["id"] in done:
                continue
            for attempt in range(3):
                try:
                    r = chat(a.url, a.model, it["prompt"], it["max_tokens"])
                    break
                except Exception as e:  # e.g. ANE "Request cancelled"; retry, then record the error
                    r = {"text": "", "error": str(e)[:300]}
                    time.sleep(5)
            f.write(json.dumps({**it, **r}, ensure_ascii=False) + "\n")
            f.flush()
            tok = (r.get("usage") or {}).get("completion_tokens")
            print(f"[{n}/{len(its)}] {it['id']} {tok} tok {r.get('seconds', 0):.1f}s {r.get('error', '')}", flush=True)
