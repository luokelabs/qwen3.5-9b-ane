"""Speed-only bench for a running Forge server. Same fixture and timing as scripts/m6_compare_bench.py
(client-side stream timing: prefill = time to first token; decode = (n-1)/(t_last - t_first)), without power.
Also records the server's own /health prefill/decode stats after each request."""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, secrets, statistics, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(FORGE / "scripts"))
from transformers import AutoTokenizer
from m6_compare_bench import fixture

import os
URL, MODEL = os.environ["URL"], os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(os.environ.get("TOK") or str(MODELS / "anemll-forge-qwen3.8-27B-192K/model"), local_files_only=True)

def health():
    with urllib.request.urlopen(URL + "/health", timeout=10) as r:
        return json.load(r)

def chat(messages, max_tokens=256):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); times = []; text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            c = d["choices"][0]["delta"].get("content") if d.get("choices") else None
            if c:
                times.append(time.time()); text.append(c)
    if not times: raise RuntimeError("no tokens streamed; see server log")
    s = "".join(text); n = len(tok.encode(s, add_special_tokens=False))
    try: h = health()
    except Exception: h = {}
    return {"ttft_s": times[0] - t0, "completion_tokens": n,
            "decode_tps_client": (n - 1) / (times[-1] - times[0]) if n > 1 and times[-1] > times[0] else None,
            "server_prefill": h.get("prefill"), "server_decode": h.get("decode"), "text_head": s[:120]}

out = {"started": time.strftime("%F %T"), "fill": {}, "tasks": {}}
for ctx in (8192, 16384):
    nonce = secrets.token_hex(4)
    msgs, n_in = fixture(tok, ctx, nonce)
    cold = chat(msgs)
    reps = [chat(msgs) for _ in range(3)]
    dec = statistics.median(r["decode_tps_client"] for r in reps)
    out["fill"][ctx] = {"input_tokens": n_in, "cold": cold, "repeats": reps,
                        "prefill_tps": n_in / cold["ttft_s"], "decode_tps_median": dec}
    print(f"[fill {ctx}] input {n_in}  cold TTFT {cold['ttft_s']:.1f}s  prefill {n_in/cold['ttft_s']:.0f} tok/s  "
          f"decode median {dec:.1f} tok/s", flush=True)

TASKS = {
    "code": "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, with three doctest examples.",
    "prose": "Write a short story of about 200 words about a lighthouse keeper who finds a message in a bottle.",
    "json": "Return only JSON: an array of 8 objects for fictional employees with fields id, name, department, salary, start_date.",
    "zh": "用中文写一段约 200 字的说明,介绍端侧大模型在手机上运行的好处和限制。",
}
for name, prompt in TASKS.items():
    rs = [chat([{"role": "user", "content": prompt}]) for _ in range(3)]
    dec = statistics.median(r["decode_tps_client"] for r in rs)
    tpc = statistics.median(r["server_decode"]["tokens_per_call"] for r in rs) if (rs[0]["server_decode"] or {}).get("tokens_per_call") else float("nan")
    out["tasks"][name] = {"runs": rs, "decode_tps_median": dec, "tokens_per_call_median": tpc}
    print(f"[task {name}] decode median {dec:.1f} tok/s  tokens/verify-call {tpc:.2f}", flush=True)

p = Path(os.environ["OUT"]); assert not p.exists(), p
p.write_text(json.dumps(out, indent=1, ensure_ascii=False)); print("saved", p)
