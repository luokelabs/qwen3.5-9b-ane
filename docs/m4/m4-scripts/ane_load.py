import os, sys, time
sys.path.insert(0, os.path.join(os.environ.get("FORGE_DIR", os.path.expanduser("~/forge-9b")), "scripts"))
from hf_release import coreai_bridge_environment
os.environ.update(coreai_bridge_environment()); sys.path.insert(0, os.environ["COREAI_BRIDGE_DIR"])
import coreai_bridge as B
for p in sys.argv[1:]:
    t = time.time()
    try:
        m = B.Model(p, compute="ane"); fs = list(m.function_names); [m.function(f) for f in fs]
        print(p.split('/')[-1], "LOADED", len(fs), "functions", f"{time.time()-t:.0f}s", flush=True)
    except Exception as e:
        print(p.split('/')[-1], "FAIL", repr(e)[:300], f"{time.time()-t:.0f}s", flush=True)
