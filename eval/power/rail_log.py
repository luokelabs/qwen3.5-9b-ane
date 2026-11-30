"""Log every SMC flt P*** key + IOReport GPU energy every 0.5 s.   python rail_log.py <out.jsonl>"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import smc_keys as S, ioreport_power as R
ks = [k for k in S.keys() if k.startswith("P") and (S.info(k) or (0, ""))[1] == "flt "]
P = R.IOPower(); f = open(sys.argv[1], "a")
while True:
    time.sleep(0.5)
    g = P.sample().get("GPU Energy", 0.0)
    f.write(json.dumps({"t": time.time(), "gpu_ior": round(g, 4), **{k: round(S.read(k) or 0.0, 4) for k in ks}}) + "\n"); f.flush()
