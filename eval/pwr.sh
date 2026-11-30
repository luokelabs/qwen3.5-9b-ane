#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# 8K/16K decode power of the served default (serve_q9.sh as is) -> results 3.36
L=${1:-vk}; SRC=$Q9_MODELS/qwen3.5-9b; R=$Q9_WORK/results; FP=$FORGE_PY
netstat -an | grep -E "\.8775 .*LISTEN" && { echo PORT_BUSY; exit 1; }
echo "q9 power $L $(date "+%F %T")" > $Q9_WORK/logs/q9_pwr.busy
$Q9/runtime/serve_q9.sh 16384 > $Q9_WORK/logs/q9_pwr_server_$L.log 2>&1 &
for i in $(seq 1 120); do grep -q "serving OpenAI API" $Q9_WORK/logs/q9_pwr_server_$L.log && break; sleep 5; done
grep -q "serving OpenAI API" $Q9_WORK/logs/q9_pwr_server_$L.log && \
  $FP $FORGE/scripts/m6_compare_bench.py --url http://127.0.0.1:8775/v1 --model q9 --tokenizer $SRC --ctx 8192,16384 --label q9_pwr_$L --power-ms 1000 --out $R/q9_pwr_${L}_power.json 2>&1 | tail -25
pkill -f "qwen38_server.py.*--port 8775"; sleep 5; rm -f $Q9_WORK/logs/q9_pwr.busy; echo PWR_DONE
