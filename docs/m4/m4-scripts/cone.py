import os
"""Walk up from a failing op: find an op whose own cone fails while every operand's cone compiles."""
import sys, subprocess, os
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "coreai"))
from strip_functions import mlir_module, graphs
from coreai.authoring.asset import AIModelAsset
from pathlib import Path
S = os.environ.get("Q9_SCRATCH", os.path.expanduser("~/q9-work/scratch"))
PY = [os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), ".venv/bin/python"), "-I"]
pkg, start = sys.argv[1], int(sys.argv[2])
m = mlir_module(AIModelAsset.load(Path(pkg)).program)
with m.context:
    g = next(graphs(m.body.region)); ops = [o.operation for o in g.regions[0].blocks[0].operations]
    real = [o for o in ops if o.name not in ("coreai.constant", "coreai.output")]
    idx = {}
    for i, o in enumerate(real):
        for r in o.results: idx[r.get_name()] = i
    def operand_ops(i):
        out = []
        for v in real[i].operands:
            try: n = v.get_name()
            except Exception: continue
            if n in idx: out.append(idx[n])
        return sorted(set(out))
    desc = {i: real[i].get_asm(print_generic_op_form=True, large_elements_limit=2)[:220] for i in range(len(real))}
cache = {}
def fails(i):
    if i in cache: return cache[i]
    d = f"{S}/fn/cone.aimodel"; subprocess.run(["rm", "-rf", d])
    subprocess.run(PY + [f"{S}/trunc.py", pkg, d, str(i)], capture_output=True)
    h = open(f"{d}/main.hash", "rb").read().hex()
    import shutil, glob
    for e in glob.glob(os.path.expanduser("~/Library/Caches/coreai-cache/*/python/") + h):
        if len(h) >= 32: shutil.rmtree(e)
    r = subprocess.run(PY + [f"{S}/ane_load.py", d], capture_output=True, text=True, cwd="/tmp")
    out = r.stdout + r.stderr
    cache[i] = ("conversion failed" in out) or ("ANECCompile() FAILED" in out)
    print(f"  op {i}: {'FAIL' if cache[i] else 'ok'}  {desc[i][:150]}", flush=True)
    return cache[i]
i = start
assert fails(i)
while True:
    bad = [j for j in operand_ops(i) if fails(j)]
    if not bad: break
    i = bad[0]
print("CULPRIT", i, desc[i])
for j in operand_ops(i): print("   input", j, desc[j])
