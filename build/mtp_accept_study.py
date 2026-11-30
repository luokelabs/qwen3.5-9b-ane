"""MTP acceptance study on the ANE target: greedy-generate with the ANE build (plain), collect the last chunk's residual
output y at every position (prompt + generated), then simulate MTP drafting offline (mtp_ref.py, BF16 weights on MPS).
usage: BUILD=<coreai build dir> SRC=<hf model dir> python mtp_accept_study.py <out.json>"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch

SRC = Path(os.environ["SRC"]); BUILD = Path(os.environ["BUILD"]); OUT = Path(sys.argv[1])
NEW = int(os.environ.get("NEW", "256")); DEPTH = int(os.environ.get("DEPTH", "7"))
os.environ.update(MODEL=str(SRC), SILU="tanh", MLP_SILU="tanh", GDN_SQ="16", GDN_SV="64", MLP_DS="1", MLP_DS_DYN="0",
                  V3_KV_IN="1", V3_PREFILL="0", EMBED_NPY=str(SRC / "embed_tokens_fp16.npy"), RUNTIME="coreai",
                  COREAI_DIR=str(BUILD), ANE_OUT=str(BUILD.parent), EXPORT_DIR=BUILD.name, CTX="8192")
sys.path.insert(0, str(FORGE / "scripts"))
from hf_release import coreai_bridge_environment  # noqa: E402
os.environ.update(coreai_bridge_environment())
sys.path.insert(0, os.environ["COREAI_BRIDGE_DIR"])
import qwen38_coreai_model as A  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtp_ref import MTP, chain_drafts, simulate  # noqa: E402

PROMPTS = {
    "code": "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, with three doctest examples.",
    "prose": "Write a short story of about 200 words about a lighthouse keeper who finds a message in a bottle.",
    "json": "Return only JSON: an array of 8 objects for fictional employees with fields id, name, department, salary, start_date.",
    "zh": "用中文写一段约 200 字的说明,介绍端侧大模型在手机上运行的好处和限制。",
    "zh_mail": "把下面这封邮件分类，只输出 JSON，字段为 category、priority、action、summary、due_date。\n邮件：李婷：王总，Q3 各渠道的销售数据请在明天上午 10 点前发给我，周会要用。如果有困难请今天告诉我。谢谢！",
    "zh_chat": "我下周要去杭州玩三天，帮我安排一个行程，包括西湖、灵隐寺和一顿当地特色菜。",
    "math": "A train leaves at 9:40 and arrives at 13:15. It stops twice for 7 minutes each. How long was it moving? Explain step by step.",
}

tok = AutoTokenizer.from_pretrained(str(SRC))
if os.environ.get("PROMPTS_JSON"):  # {name: prompt}, e.g. long-context cases
    PROMPTS = json.loads(Path(os.environ["PROMPTS_JSON"]).read_text())
m = A.CoreAIQwen(ladder=[8192], log=print, kv_cache_dtype="auto")
last = m.chunks[-1]


def y_rows(n):
    return np.array(last["ow"][m._last]["y"][0, :, 0, :n].T, dtype=np.float32)


def run(prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  enable_thinking=False, tokenize=True)
    ids = [int(t) for t in (ids["input_ids"] if hasattr(ids, "keys") else ids)]
    m.reset(shrink=False)
    ys, i = [], 0
    while i < len(ids):                       # same blocking as CoreAIQwen.feed, keeping every row's y
        r = len(ids) - i
        if r > m.T and m.has_prefill():
            blk = ids[i:i + min(r, m.tp())]; logits = m.prefill_block(blk); ys.append(y_rows(len(blk)))
        else:
            blk = ids[i:i + m.T]; logits = m.call(blk)[len(blk) - 1]; ys.append(y_rows(len(blk))); m.accept(len(blk))
        i += len(blk)
    gen, ane_top = [], []
    t = int(np.argmax(logits)); t0 = time.time()
    for _ in range(NEW):
        gen.append(t)
        if t in (tok.eos_token_id, 248046, 248044):
            break
        lg = m.step(t); ys.append(y_rows(1)); t = int(np.argmax(lg)); ane_top.append(t)
    dt = time.time() - t0
    return ids, gen, np.concatenate(ys), ane_top, dt


mtp = MTP(SRC)
res = {"build": str(BUILD), "new": NEW, "depth": DEPTH, "prompts": {}}
tot = {k: [0, 0] for k in range(1, DEPTH + 1)}
for name, prompt in PROMPTS.items():
    ids, gen, y, ane_top, dt = run(prompt)
    toks = torch.tensor(ids + gen)
    if os.environ.get("DUMP"):
        Path(os.environ["DUMP"]).mkdir(parents=True, exist_ok=True)
        np.savez(Path(os.environ["DUMP"]) / f"{name}.npz", ids=np.array(ids), gen=np.array(gen), y=y.astype(np.float16))
    hs = mtp.norm_target(torch.from_numpy(y[: len(toks)]))
    host_top = mtp.logits(hs[len(ids):len(toks) - 1]).argmax(-1).cpu().tolist()   # host head vs ANE head check
    agree = float(np.mean([a == b for a, b in zip(host_top, ane_top)])) if ane_top else None
    drafts = chain_drafts(mtp, toks, hs, len(ids), DEPTH)
    r = {"prompt_tokens": len(ids), "gen_tokens": len(gen), "plain_tps": round(len(gen) / dt, 1),
         "host_head_agree": agree, "text": tok.decode(gen)[:200]}
    first = drafts[0, len(ids) - 1: len(toks) - 2] == toks[len(ids) + 1:]
    r["step1_acc"] = round(float(first.float().mean()), 3)
    for k in range(1, DEPTH + 1):
        c, mk = simulate(toks, drafts, len(ids), k)
        r[f"tau_k{k}"] = round(mk / c, 3); tot[k][0] += c; tot[k][1] += mk
    res["prompts"][name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k != "text"}), flush=True)
res["tau_all"] = {k: round(v[1] / v[0], 3) for k, v in tot.items()}
print("tau_all", res["tau_all"], flush=True)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("WROTE", OUT)
