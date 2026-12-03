import os
"""Replace FP8 fake-quant pairs (coreai.quantize -> f8, coreai.dequantize -> f16) with the f16 input; save new package."""
import sys, time
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "coreai"))
from strip_functions import mlir_module
from coreai.authoring.asset import AIModelAsset
src, dst = sys.argv[1], sys.argv[2]
t = time.time(); prog = AIModelAsset.load(src).program; m = mlir_module(prog)
def walk(op):
    for r in op.regions:
        for b in r.blocks:
            for o in list(b.operations):
                yield o
                yield from walk(o.operation)
pairs = bad = 0
with m.context:
    for o in list(walk(m.operation)):
        op = o.operation
        if op.name != "coreai.dequantize": continue
        q = op.operands[0].owner
        if getattr(q, "name", None) != "coreai.quantize" or not any(t in str(q.results[0].type) for t in ("f8E","xsi8>")): continue
        x = q.operands[0]
        if str(x.type) != str(op.results[0].type): bad += 1; continue
        op.results[0].replace_all_uses_with(x); op.erase(); pairs += 1
    # drop now-unused fp8 quantize ops
    for o in list(walk(m.operation)):
        op = o.operation
        if op.name == "coreai.quantize" and any(t in str(op.results[0].type) for t in ("f8E","xsi8>")) and len(list(op.results[0].uses)) == 0:
            op.erase()
    left = sum(1 for o in walk(m.operation) if any("f8E" in str(r.type) for r in o.operation.results) and o.operation.name != "coreai.constant")
from pathlib import Path; prog.save_asset(Path(dst))
print(f"{src.split('/')[-1]}: removed {pairs} fp8 pairs, mismatched {bad}, fp8 ops left {left}, {time.time()-t:.0f}s", flush=True)
