import os
"""Truncate the (single) function of a package after its N-th non-constant op; output that op's first result."""
import sys
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "coreai"))
from strip_functions import mlir_module, graphs
from coreai.authoring.asset import AIModelAsset
from coreai._compiler import ir
from pathlib import Path
src, dst, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
prog = AIModelAsset.load(src).program; m = mlir_module(prog)
with m.context:
    g = next(graphs(m.body.region)); blk = g.regions[0].blocks[0]
    ops = list(blk.operations); real = [o for o in ops if o.operation.name not in ("coreai.constant", "coreai.output")]
    if N < 0: print(len(real)); sys.exit()
    cut = real[N].operation; v = cut.results[0]
    print("cut at", N, cut.name, str(v.type)[:80], flush=True)
    idx = [o.operation for o in ops].index(cut)
    out = ops[-1].operation
    with ir.InsertionPoint(out), out.location:
        ir.Operation.create("coreai.output", operands=[v])
    out.erase()
    for o in reversed(ops[idx + 1:-1]):
        o.operation.erase()
    # dead code elimination
    changed = True
    while changed:
        changed = False
        for o in reversed(list(blk.operations)):
            op = o.operation
            if op.name != "coreai.output" and all(len(list(r.uses)) == 0 for r in op.results):
                op.erase(); changed = True
    ft = ir.TypeAttr(g.operation.attributes["function_type"]).value
    ins = ir.FunctionType(ft).inputs
    g.operation.attributes["function_type"] = ir.TypeAttr.get(ir.FunctionType.get(ins, [v.type]))
    g.operation.attributes["res_attrs"] = ir.ArrayAttr.get([ir.DictAttr.get({"coreai.name": ir.StringAttr.get("y")})])
    print("verify", m.operation.verify(), flush=True)
prog.save_asset(dst)
