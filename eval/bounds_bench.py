"""Boundary tests against any OpenAI server (ANE serve_q9.sh or mlx_lm.server).
    python bounds_bench.py <url /v1> <model> <label> <task>
tasks:
  cmmlu   5 questions per CMMLU subject (seed 1, ~335), greedy, thinking off -> $Q9_WORK/quality/q9_cmmlu5_<label>.jsonl
  write   30 zh long-writing prompts, greedy, 800 tokens -> $Q9_WORK/quality/q9_zhwrite_<label>.jsonl
  greedy|sample|think   decode speed + power on the zh hold-out prompts -> $Q9_WORK/results/q9_bnd_<task>_<label>.json
          greedy: temp 0; sample: temp 0.7 top_p 0.8 top_k 20 presence 1.5 (Qwen non-thinking defaults), 256 tokens,
          40 prompts; think: thinking on, temp 1.0 top_p 0.95 top_k 20 presence 0, 1024 tokens, no thinking budget,
          20 prompts. Power: mactop total (same as 3.37); SMC rails logged separately by rail_log.py."""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import csv, io, json, random, sys, time, urllib.request, zipfile
from pathlib import Path

H = Path.home()
sys.path.insert(0, str(FORGE / "scripts"))
url, model, label, task = sys.argv[1:5]

WRITE = [
    "写一篇八百字左右的散文，题目是《秋天的江南》。",
    "以“一封寄给十年后自己的信”为题，写一封真诚的信。",
    "写一个关于外卖骑手和独居老人的温情短篇小说，约八百字。",
    "请为一家社区咖啡馆写一份开业宣传文案，风格温暖，有画面感。",
    "解释一下为什么天空是蓝色的，要求面向初中生，通俗易懂，举生活中的例子。",
    "写一篇议论文：年轻人应不应该“躺平”？观点鲜明，论据充分。",
    "用鲁迅杂文的风格，写一篇关于“手机依赖”的短文。",
    "写一份产品经理的年终述职报告提纲，并把其中“项目成果”部分展开写完整。",
    "给一位刚失恋的朋友写一段安慰的话，真诚，不要说教。",
    "写一首现代诗，主题是“地铁里的清晨”，不少于二十行。",
    "介绍一下中国古代的科举制度，包括起源、发展、主要环节和影响。",
    "写一篇游记：第一次去敦煌莫高窟的见闻与感受。",
    "请以历史老师的口吻，讲讲赤壁之战的来龙去脉。",
    "写一篇关于“远程办公利与弊”的分析文章，要求结构清晰，有小标题。",
    "写一个悬疑短篇故事的开头，约六百字，要求设置悬念，结尾留下钩子。",
    "为一款面向老年人的健康手环写一篇用户使用指南，语言简单亲切。",
    "写一篇演讲稿，主题是“读书的意义”，适合在高中毕业典礼上演讲。",
    "用通俗的语言解释什么是通货膨胀，以及它对普通人生活的影响。",
    "写一段相声的开场对话，主题是“现代人的养生”，要有包袱。",
    "写一篇关于家乡春节习俗的回忆性散文。",
    "请写一份周末两天的杭州旅行攻略，包括路线、美食和注意事项。",
    "写一篇影评，评价电影《流浪地球》的优点和不足。",
    "以一只流浪猫的视角，写一篇童话故事。",
    "给公司全体员工写一封关于加强信息安全的倡议书。",
    "写一篇科普文章：人工智能是如何“学习”的？面向没有技术背景的读者。",
    "写一篇关于“父亲的背影”的记叙文，不要模仿朱自清的原文，写自己的故事。",
    "请分析一下《红楼梦》中林黛玉和薛宝钗两个人物的性格差异。",
    "写一则小区物业关于停水检修的通知，然后再写一条更轻松幽默的版本发在业主群里。",
    "写一篇八百字的读后感，书目是《活着》。",
    "写一篇关于城市夜跑的随笔，要有细节描写和个人感悟。",
]


def chat(msgs, max_tokens, extra):
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, **extra}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; parts, think, usage = [], [], None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:]); usage = d.get("usage") or usage
            for c in d.get("choices", []):
                de = c.get("delta", {})
                th = (de.get("reasoning_content") or "") + (de.get("reasoning") or ""); tx = de.get("content") or ""
                if th or tx:
                    now = time.time(); first = first or now; last = now
                think.append(th); parts.append(tx)
    return {"t0": t0, "t_first": first, "t_last": last, "tokens": (usage or {}).get("completion_tokens", 0),
            "text": "".join(parts), "reasoning": "".join(think)}


GREEDY = {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

if task == "cmmlu":
    rng = random.Random(1)
    z = zipfile.ZipFile(WORK / "data/cmmlu/cmmlu_v1_0_1.zip")
    out = WORK / f"quality/q9_cmmlu5_{label}.jsonl"; right = n = 0
    with open(out, "w") as f:
        for name in sorted(x for x in z.namelist() if x.startswith("test/") and x.endswith(".csv")):
            rows = list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8")))
            for r in rng.sample(rows, 5):
                q = (f"以下是关于{Path(name).stem}的单项选择题,请直接给出正确答案的选项字母,不要解释。\n\n{r['Question']}\n"
                     f"A. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n答案:")
                o = chat([{"role": "user", "content": q}], 16, GREEDY)
                pred = next((ch for ch in o["text"].strip() if ch in "ABCD"), "")
                ok = pred == r["Answer"]; right += ok; n += 1
                f.write(json.dumps({"id": f"{Path(name).stem}/{r['']}", "pred": pred, "answer": r["Answer"], "ok": ok,
                                    "text": o["text"]}, ensure_ascii=False) + "\n")
    print(f"[{label}] cmmlu5 {right}/{n} = {right / n:.1%}", flush=True)

elif task == "write":
    out = WORK / f"quality/q9_zhwrite_{label}.jsonl"
    with open(out, "w") as f:
        for i, p in enumerate(WRITE):
            o = chat([{"role": "user", "content": p}], 800, GREEDY)
            f.write(json.dumps({"i": i, "prompt": p, "text": o["text"], "tokens": o["tokens"]}, ensure_ascii=False) + "\n")
    print(f"[{label}] write {len(WRITE)} done", flush=True)

else:
    import m6_compare_bench as M
    cfg = {"greedy": (GREEDY, 256, 40),
           "sample": ({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
                       "chat_template_kwargs": {"enable_thinking": False}}, 256, 40),
           "think": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
                      "thinking_budget": 0, "chat_template_kwargs": {"enable_thinking": True}}, 1024, 20)}[task]
    extra, mt, np_ = cfg
    # the 40 zh hold-out prompts (last 40 of ft/train.meta.json by i) ship as eval/zh_holdout40.json
    hold = Path(__file__).resolve().parent / "zh_holdout40.json"
    meta = (json.load(open(hold)) if hold.exists() else
            sorted(json.load(open(WORK / "ft/train.meta.json")), key=lambda m: m["i"])[-40:])[:np_]
    pw = M.Power(1000); time.sleep(3)
    chat([{"role": "user", "content": "你好"}], 16, GREEDY)
    time.sleep(2); t = time.time(); time.sleep(20); idle = pw.window(t, time.time())
    recs, tok, dt, ej, enet = [], 0, 0.0, 0.0, 0.0
    for m in meta:
        r = chat([{"role": "user", "content": m["prompt"]}], mt, extra)
        if not r["t_first"] or r["tokens"] < 2:
            continue
        w = pw.window(r["t_first"], r["t_last"], idle["mean_w"]); n = r["tokens"] - 1; d = r["t_last"] - r["t_first"]
        recs.append({"i": m["i"], "tokens": r["tokens"], "t_first": r["t_first"], "t_last": r["t_last"],
                     "reasoning_chars": len(r["reasoning"]), "power": w})
        if w:
            tok += n; dt += d; ej += w["energy_j"]; enet += w["net_energy_j"]
    time.sleep(2); pw.stop()
    res = {"label": label, "task": task, "params": extra, "max_tokens": mt, "requests": len(recs), "decode_tokens": tok,
           "decode_tps": tok / dt, "mean_w": ej / dt, "j_per_token": ej / tok, "net_j_per_token": enet / tok,
           "idle_w": idle["mean_w"]["total_power"], "recs": recs}
    json.dump(res, open(WORK / f"results/q9_bnd_{task}_{label}.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{label}] {task}: {len(recs)} req, {tok} tok in {dt:.1f}s -> {tok / dt:.1f} tok/s, {ej / dt:.1f} W, "
          f"{ej / tok:.3f} J/token (net {enet / tok:.3f})", flush=True)
