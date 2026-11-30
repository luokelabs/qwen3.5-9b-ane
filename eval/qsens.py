"""Quantization sensitivity on the GPU: qt_model (the ANE build's effective weights) with one group of tensors put back
to the bf16 original, scored on the 335-question CMMLU (5 per subject, seed 1, same prompts as bounds_bench cmmlu).
    python qsens.py <out.jsonl> <variant> [<variant> ...]
variant: base | head | mlp | mixer | L<a>-<b> (all linears of layers a..b) | mlp:<a>-<b> | mixer:<a>-<b>
         | file:<safetensors>  (replace tensors from a file in qt naming, e.g. a new quant to test)"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import csv, io, json, random, sys, time, zipfile, re
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate
from mlx_lm.sample_utils import make_sampler

H = Path.home(); QT = WORK / "kd/qt_model"; HF = MODELS / "qwen3.5-9b"
model, tok = load(str(QT))
qix = json.load(open(QT / "model.safetensors.index.json"))["weight_map"]
hix = json.load(open(HF / "model.safetensors.index.json"))["weight_map"]
LIN = re.compile(r"\.(mlp\.(gate|up|down)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj)\.weight$")


def keys(v):
    out = []
    for k in qix:
        m = re.match(r"language_model\.model\.layers\.(\d+)\.", k)
        if v == "head":
            if k == "language_model.lm_head.weight":
                out.append(k)
            continue
        if not m or not LIN.search(k):
            continue
        L = int(m.group(1)); kind = "mlp" if ".mlp." in k else "mixer"
        if v in ("mlp", "mixer") and kind == v:
            out.append(k)
        elif v.startswith("L"):
            a, b = map(int, v[1:].split("-"))
            if a <= L <= b:
                out.append(k)
        elif ":" in v and not v.startswith("file:"):
            g, r = v.split(":"); a, b = map(int, r.split("-"))
            if g == kind and a <= L <= b:
                out.append(k)
    return out


def hf_name(k):
    return "lm_head.weight" if k == "language_model.lm_head.weight" else k.replace("language_model.model.", "model.language_model.")


def tensors(names, src):
    by = {}
    for k in names:
        by.setdefault((src / (hix if src == HF else qix)[hf_name(k) if src == HF else k]), []).append(k)
    out = {}
    for f, ks in by.items():
        w = mx.load(str(f))
        for k in ks:
            out[k] = w[hf_name(k) if src == HF else k].astype(mx.float16)
    return out


def setw(d):
    model.load_weights(list(d.items()), strict=False); mx.eval(model.parameters())


rng = random.Random(1); Q = []
z = zipfile.ZipFile(WORK / "data/cmmlu/cmmlu_v1_0_1.zip")
for name in sorted(x for x in z.namelist() if x.startswith("test/") and x.endswith(".csv")):
    rows = list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8")))
    for r in rng.sample(rows, 5):
        q = (f"以下是关于{Path(name).stem}的单项选择题,请直接给出正确答案的选项字母,不要解释。\n\n{r['Question']}\n"
             f"A. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n答案:")
        Q.append((f"{Path(name).stem}/{r['']}", tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                  add_generation_prompt=True, enable_thinking=False), r["Answer"]))
import os
if os.environ.get("BENCH") == "mmlu":  # English MMLU: 5 questions per subject (seed 1), same answer format
    import pyarrow.parquet as pq
    rows = pq.read_table(str(WORK / "data/mmlu/test.parquet")).to_pylist()
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["subject"], []).append((i, r))
    rng = random.Random(1); Q = []
    for sub in sorted(by):
        for i, r in rng.sample(by[sub], 5):
            c = r["choices"]
            q = (f"The following is a multiple choice question about {sub.replace('_', ' ')}. Answer with only the letter "
                 f"of the correct option, no explanation.\n\n{r['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:")
            Q.append((f"{sub}/{i}", tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                      add_generation_prompt=True, enable_thinking=False), "ABCD"[r["answer"]]))
greedy = make_sampler(0.0)
out = open(sys.argv[1], "a")
for v in sys.argv[2:]:
    t = time.time()
    if v.startswith("file:"):
        new = {k: a.astype(mx.float16) for k, a in mx.load(v[5:]).items()}; names = list(new)
    else:
        names = keys(v) if v != "base" else []; new = tensors(names, HF)
    if names:
        setw(new)
    del new
    right, preds = 0, {}
    for qid, p, ans in Q:
        txt = generate(model, tok, p, max_tokens=4, sampler=greedy, verbose=False)
        pred = next((c for c in txt.strip() if c in "ABCD"), ""); preds[qid] = pred; right += pred == ans
    out.write(json.dumps({"variant": v, "n_tensors": len(names), "right": right, "n": len(Q), "preds": preds}) + "\n"); out.flush()
    print(f"[{v}] {len(names)} tensors bf16 -> CMMLU {right}/{len(Q)} = {right / len(Q):.1%} ({time.time() - t:.0f}s)", flush=True)
    if names:
        setw(tensors(names, QT))  # back to the quantized weights
