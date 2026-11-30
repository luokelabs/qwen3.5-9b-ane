#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)/env.sh"
# Identify SMC power rails: log every flt P*** key + IOReport GPU energy at 0.5 s while running idle / CPU / GPU / ANE phases.
cd $Q9/eval/power; L=$Q9_WORK/results/q9_rail_probe.jsonl; rm -f $L
echo "q9 rail probe $(date "+%F %T")" > $Q9_WORK/logs/q9_rail.busy
/usr/bin/python3 - > $L <<'PY' &
import sys, time, json; sys.path.insert(0, ".")
import smc_keys as S, ioreport_power as R
ks = [k for k in S.keys() if k.startswith("P") and (S.info(k) or (0, ""))[1] == "flt "]
P = R.IOPower()
while True:
    time.sleep(0.5)
    g = P.sample().get("GPU Energy", 0.0)
    print(json.dumps({"t": time.time(), "gpu_ior": g, **{k: S.read(k) for k in ks}}), flush=True)
PY
LOG=$!
ph() { echo "{\"phase\": \"$1\", \"t\": $(python3 -c 'import time;print(time.time())')}" >> $Q9_WORK/results/q9_rail_phases.jsonl; }
rm -f $Q9_WORK/results/q9_rail_phases.jsonl
sleep 2; ph idle; sleep 15
ph cpu; for i in 1 2 3 4 5 6; do (timeout 15 yes > /dev/null &) ; done; sleep 16
ph idle2; sleep 10
ph gpu; $MLX_PY -c "
import mlx.core as mx, time
a = mx.random.normal((4096, 4096)); t = time.time()
while time.time() - t < 15: mx.eval(a @ a)
"; ph idle3; sleep 10
# ANE: the default server decoding one long zh answer
$Q9/runtime/serve_q9.sh 4096 > $Q9_WORK/logs/q9_rail_ane.log 2>&1 &
for i in $(seq 1 120); do grep -q "serving OpenAI API" $Q9_WORK/logs/q9_rail_ane.log && break; sleep 5; done
sleep 10; ph idle4; sleep 10; ph ane
curl -s http://127.0.0.1:8775/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"q9","messages":[{"role":"user","content":"写一篇一千字的散文，题目是秋天的江南。"}],"max_tokens":1200,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' > /dev/null
ph idle5; sleep 10; ph end
pkill -f "qwen38_server.py.*--port 8775"; kill $LOG
rm -f $Q9_WORK/logs/q9_rail.busy; echo RAIL_DONE
