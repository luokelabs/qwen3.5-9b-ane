import os
"""Rewrite large INT8 per-channel weights (coreai.blockwise_shift_scale on si8, zero point/offset 0) as an exact
per-row LUT8: ui8 indices (q+128) + per-row 256-entry fp16 table ((k-128)*scale). Usage: SRC.aimodel DST.aimodel [min_elems]"""
import sys, re, time, binascii
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "coreai"))
from strip_functions import mlir_module
from coreai.authoring.asset import AIModelAsset
from coreai._compiler import ir
from pathlib import Path
import numpy as np
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 4 * 1024 * 1024 + 1
t0 = time.time(); prog = AIModelAsset.load(src).program; m = mlir_module(prog)
def walk(op):
    for r in op.regions:
        for b in r.blocks:
            for o in list(b.operations):
                yield o; yield from walk(o.operation)
def resname(v):
    a = str(v.owner.attributes["value"]); mm = re.search(r"dense_resource<(\w+)>", a); return mm.group(1) if mm else None
def dense_zero(v):
    return "dense<0" in str(v.owner.attributes["value"]) or "dense<0.0" in str(v.owner.attributes["value"])
with m.context:
    targets, need = [], set()
    for o in walk(m.operation):
        op = o.operation
        if op.name != "coreai.blockwise_shift_scale": continue
        dt = ir.RankedTensorType(op.operands[0].type)
        if "si8" not in str(dt) or np.prod(dt.shape) < MIN: continue
        assert dense_zero(op.operands[2]) and dense_zero(op.operands[3]), "nonzero zero-point/offset"
        rq, rs = resname(op.operands[0]), resname(op.operands[1]); assert rq and rs
        targets.append((op, rq, rs)); need |= {rq, rs}
    print(f"{len(targets)} large INT8 matrices", flush=True)
    text = m.operation.get_asm(large_elements_limit=16)
    blobs = {}
    for name in need:
        i = text.index(f"      {name}: \"0x") + len(name) + 11
        j = text.index('"', i); blobs[name] = binascii.unhexlify(text[i + 8:j])   # skip 4-byte alignment header
    del text
    made, keep = {}, []
    for op, rq, rs in targets:
        dt = ir.RankedTensorType(op.operands[0].type); C, K = dt.shape[0], dt.shape[1]
        q = np.frombuffer(blobs[rq], dtype=np.int8).reshape(C, K, 1, 1)
        s = np.frombuffer(blobs[rs], dtype=np.float16).reshape(C)
        idx = (q.astype(np.int16) + 128).astype(np.uint8)
        lut = (np.arange(-128, 128, dtype=np.float16)[None, :] * s[:, None]).astype(np.float16).reshape(C, 1, 1, 1, 256, 1)
        ui8, f16 = ir.IntegerType.get_unsigned(8), ir.F16Type.get()
        with ir.InsertionPoint(op), op.location:
            ti = ir.RankedTensorType.get([C, K, 1, 1], ui8); tl = ir.RankedTensorType.get([C, 1, 1, 1, 256, 1], f16)
            ta = ir.RankedTensorType.get([], ir.IntegerType.get_signed(16))
            if rq not in made:
                made[rq] = (ir.DenseResourceElementsAttr.get_from_buffer(memoryview(idx.reshape(-1)), rq + "_lut8i", ti),
                            ir.DenseResourceElementsAttr.get_from_buffer(memoryview(lut.reshape(-1)), rq + "_lut8t", tl))
                keep += [idx, lut]
            ci = ir.Operation.create("coreai.constant", results=[ti], attributes={"value": made[rq][0]})
            cl = ir.Operation.create("coreai.constant", results=[tl], attributes={"value": made[rq][1]})
            ca = ir.Operation.create("coreai.constant", results=[ta], attributes={"value": ir.DenseElementsAttr.get(np.zeros((), np.int16), type=ta)})
            new = ir.Operation.create("coreai.lut_to_dense", results=[op.results[0].type], operands=[ci.result, cl.result, ca.result])
        op.results[0].replace_all_uses_with(new.result); op.erase()
    # drop dead constants
    for o in list(walk(m.operation)):
        if o.operation.name == "coreai.constant" and len(list(o.operation.results[0].uses)) == 0: o.operation.erase()
    print("verify", m.operation.verify(), flush=True)
prog.save_asset(dst)
print(f"{src.name}: {len(targets)} INT8 -> LUT8, {time.time() - t0:.0f}s", flush=True)
