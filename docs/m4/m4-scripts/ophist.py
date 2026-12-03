import os
import sys, collections
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "coreai"))
from strip_functions import mlir_module, graphs
from coreai.authoring.asset import AIModelAsset
from pathlib import Path
def walk(op):
    for r in op.regions:
        for b in r.blocks:
            for o in b.operations:
                yield o; yield from walk(o.operation)
for p in sys.argv[1:]:
    m = mlir_module(AIModelAsset.load(Path(p)).program)
    with m.context:
        for g in graphs(m.body.region):
            c = collections.Counter(o.operation.name for o in walk(g.operation))
            print(Path(p).name, g.sym_name.value, sum(c.values()), dict(sorted(c.items())))
