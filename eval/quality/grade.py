"""Grade quality-pilot answers. IFEval: official verifiers via lm_eval.tasks.ifeval.utils.process_results.
HumanEval+: evalplus (base + plus tests) on the sampled problems. CMMLU: first A-D letter in the reply.

    python grade.py ane.jsonl gpu.jsonl
"""
import json, re, subprocess, sys, tempfile
from pathlib import Path

from lm_eval.tasks.ifeval.utils import process_results


def code_of(text, entry_point, prompt):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = max(m, key=len) if m else text
    if f"def {entry_point}" not in code:
        code = prompt + code
    return code


def humaneval(rows, tag):
    from evalplus.data import get_human_eval_plus
    he = get_human_eval_plus()
    mine = {r["doc"]["task_id"]: code_of(r["text"], r["doc"]["entry_point"], r["doc"]["prompt"]) for r in rows}
    d = Path(tempfile.mkdtemp(prefix=f"he_{tag}_"))
    samples = d / "samples.jsonl"
    with open(samples, "w") as f:
        for tid in he:  # evalplus wants every task; unsampled ones get a stub and are ignored below
            f.write(json.dumps({"task_id": tid, "solution": mine.get(tid, "def _(): pass\n")}) + "\n")
    subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", "humaneval", "--samples", str(samples),
                    "--i-just-wanna-run"], check=True, env={**__import__("os").environ, "EVALPLUS_MAX_MEMORY_BYTES": "-1"}, capture_output=True)
    res = json.load(open(next(d.glob("*eval_results.json"))))["eval"]
    out = {}
    for tid in mine:
        r = res[tid][0]
        out[tid] = {"base": r["base_status"] == "pass", "plus": r["base_status"] == "pass" and r["plus_status"] == "pass"}
    return out


def grade(path):
    rows = [json.loads(l) for l in open(path)]
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    per = {}
    ife = []
    for r in by.get("ifeval", []):
        s = process_results(r["doc"], [r["text"]])
        ife.append(s)
        per[r["id"]] = s["prompt_level_strict_acc"]
    he = humaneval(by.get("humaneval", []), Path(path).stem)
    for tid, v in he.items():
        per[f"humaneval/{tid}"] = v["plus"]
    cm = []
    for r in by.get("cmmlu", []):
        m = re.search(r"[ABCD]", r["text"])
        ok = bool(m) and m.group(0) == r["doc"]["answer"]
        cm.append(ok)
        per[r["id"]] = ok
    inst = [x for s in ife for x in s["inst_level_strict_acc"]]
    summ = {
        "ifeval_prompt_strict": sum(s["prompt_level_strict_acc"] for s in ife) / len(ife),
        "ifeval_inst_strict": sum(inst) / len(inst),
        "ifeval_prompt_loose": sum(s["prompt_level_loose_acc"] for s in ife) / len(ife),
        "humaneval_base": sum(v["base"] for v in he.values()) / len(he),
        "humaneval_plus": sum(v["plus"] for v in he.values()) / len(he),
        "cmmlu": sum(cm) / len(cm),
        "n": {"ifeval": len(ife), "humaneval": len(he), "cmmlu": len(cm)},
        "errors": sum(1 for r in rows if r.get("error")),
        "truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows),
        "seconds": sum(r.get("seconds", 0) for r in rows),
    }
    return summ, per, {r["id"]: r["text"] for r in rows}


if __name__ == "__main__":
    res = {p: grade(p) for p in sys.argv[1:]}
    for p, (s, _, _) in res.items():
        print(p, json.dumps(s, ensure_ascii=False))
    if len(res) == 2:
        (pa, (_, a, ta)), (pb, (_, b, tb)) = res.items()
        common = sorted(set(a) & set(b))
        print(f"paired items {len(common)}; identical replies {sum(ta[i] == tb[i] for i in common)}")
        for task in ("ifeval", "humaneval", "cmmlu"):
            ids = [i for i in common if i.startswith(task)]
            only_a = [i for i in ids if a[i] and not b[i]]
            only_b = [i for i in ids if b[i] and not a[i]]
            print(f"{task}: right only in {Path(pa).stem} {len(only_a)}, right only in {Path(pb).stem} {len(only_b)}")
            for i in only_a + only_b:
                print("   ", "A" if i in only_a else "B", i)
