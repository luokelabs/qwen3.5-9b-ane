"""Evict stale Core AI cache entries of MY MTP packages only (nilError at function load), then reload to recompile."""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(FORGE / "scripts"))
from hf_release import coreai_bridge_environment
os.environ.update(coreai_bridge_environment()); sys.path.insert(0, os.environ["COREAI_BRIDGE_DIR"])
import coreai_bridge as B
def ok(p):
    try:
        m = B.Model(p, compute="ane"); [m.function(f) for f in m.function_names]; return True
    except Exception:
        return False
for p in sys.argv[1:]:
    p = Path(p); t = time.time(); r = ok(p); note = ""
    if not r:
        h = (p / "main.hash").read_bytes().hex()
        for e in Path.home().glob("Library/Caches/coreai-cache/*/python/" + h):  # dir per OS build
            shutil.rmtree(e); note = " evicted"
        r = ok(p)
    print(p.name, "ok" if r else "FAIL", note, f"{time.time() - t:.0f}s", flush=True)
