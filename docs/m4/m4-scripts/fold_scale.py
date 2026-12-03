import os
"""Fold the per-output-channel scale after a LUT-weight conv2d into a per-row(-group) LUT:
conv2d(x, lut_to_dense(idx, LUT[1,1,1,1,16,V])) * s[1,C,1,1]  ->  conv2d(x, lut_to_dense(idx, LUT'[C/V,1,1,1,16,V])).
Usage: SRC.aimodel DST.aimodel"""
import sys, re, time, binascii
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "coreai"))
from strip_functions import mlir_module
from coreai.authoring.asset import AIModelAsset
from coreai._compiler import ir
from pathlib import Path
import numpy as np
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
t0 = time.time(); prog = AIModelAsset.load(src).program; m = mlir_module(prog)
def walk(op):
    for r in op.regions:
        for b in r.blocks:
            for o in list(b.operations):
                yield o; yield from walk(o.operation)
def const_attr(v):
    o = v.owner
    return o.attributes["value"] if getattr(o, "name", None) == "coreai.constant" else None
with m.context:
    cand, need = [], set()
    for o in walk(m.operation):
        op = o.operation
        if op.name != "coreai.conv2d": continue
        w = op.operands[1].owner
        if getattr(w, "name", None) != "coreai.lut_to_dense": continue
        lutA, axA = const_attr(w.operands[1]), const_attr(w.operands[2])
        if lutA is None or axA is None or "dense<0>" not in str(axA): continue
        lt = ir.RankedTensorType(w.operands[1].type).shape
        if lt[:4] != [1, 1, 1, 1]: continue
        uses = list(op.results[0].uses)
        if len(uses) != 1: continue
        mul = uses[0].owner
        if mul.name != "coreai.decomposable.broadcasting_mul": continue
        other = mul.operands[1] if mul.operands[0] == op.results[0] else mul.operands[0]
        sA = const_attr(other)
        C = ir.RankedTensorType(w.results[0].type).shape[0]
        if sA is None or ir.RankedTensorType(other.type).shape != [1, C, 1, 1]: continue
        cand.append((op, w, mul, other, lutA, sA))
        for a in (lutA, sA):
            mm = re.search(r"dense_resource<(\w+)>", str(a))
            if mm: need.add(mm.group(1))
    print(f"{len(cand)} conv+scale patterns", flush=True)
    text = m.operation.get_asm(large_elements_limit=16) if need else ""
    blobs = {}
    for name in need:
        i = text.index(f"      {name}: \"0x") + len(name) + 11
        j = text.index('"', i); blobs[name] = binascii.unhexlify(text[i + 8:j])
    del text
    def arr(a, v):
        t = ir.RankedTensorType(v.type); mm = re.search(r"dense_resource<(\w+)>", str(a))
        if mm: return np.frombuffer(blobs[mm.group(1)], dtype=np.float16).reshape(t.shape)
        return np.array(ir.DenseElementsAttr(a), dtype=np.float16).reshape(t.shape)
    made, keep = {}, []
    for op, w, mul, other, lutA, sA in cand:
        lut = arr(lutA, w.operands[1]); s = arr(sA, other).reshape(-1)
        V = lut.shape[-1]; C = s.shape[0]
        key = (str(lutA)[:200], str(sA)[:200], V, C)
        if key not in made:
            new = (lut.reshape(1, 16, V).astype(np.float32) * s.reshape(C // V, 1, V).astype(np.float32)).astype(np.float16)
            new = np.ascontiguousarray(new.reshape(C // V, 1, 1, 1, 16, V)); keep.append(new)
            tl = ir.RankedTensorType.get(list(new.shape), ir.F16Type.get(), loc=ir.Location.unknown())
            nm = "fold_" + str(abs(hash(key)))
            made[key] = (ir.DenseResourceElementsAttr.get_from_buffer(memoryview(new.reshape(-1)), nm, tl), tl)
        attr, tl = made[key]
        with ir.InsertionPoint(w), w.location:
            cl = ir.Operation.create("coreai.constant", results=[tl], attributes={"value": attr})
            nw = ir.Operation.create("coreai.lut_to_dense", results=[w.results[0].type], operands=[w.operands[0], cl.result, w.operands[2]])
        op.operands[1] = nw.result
        mul.results[0].replace_all_uses_with(op.results[0]); mul.erase()
    for _ in range(3):
        for o in list(walk(m.operation)):
            p = o.operation
            if p.name in ("coreai.constant", "coreai.lut_to_dense") and all(len(list(r.uses)) == 0 for r in p.results): p.erase()
    print("verify", m.operation.verify(), flush=True)
prog.save_asset(dst)
print(f"{src.name}: folded {len(cand)}, {time.time() - t0:.0f}s", flush=True)
