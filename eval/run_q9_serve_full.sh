#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# full test of the served config (serve_q9.sh as is: prefix cache, stash): speed + power (8K/16K) + 160-question quality
# usage: run_q9_serve_full.sh <label> [VAR=val ...]   (env passes through to serve_q9.sh)
set -x
L=$1; shift; export "$@"
SRC=$Q9_MODELS/qwen3.5-9b; R=$Q9_WORK/results; Q=$Q9_WORK/quality; FP=$FORGE_PY; QP=$QUAL_PY
netstat -an | grep -E "\.8775 .*LISTEN" && { echo PORT_BUSY; exit 1; }
echo "q9 served-config full test $L $(date "+%F %T")" > $Q9_WORK/logs/q9_servefull.busy
${SERVE:-$Q9/runtime/serve_q9.sh} 16384 > $Q9_WORK/logs/q9_sf_server_$L.log 2>&1 &
for i in $(seq 1 120); do grep -q "serving OpenAI API" $Q9_WORK/logs/q9_sf_server_$L.log && break; sleep 5; done
if grep -q "serving OpenAI API" $Q9_WORK/logs/q9_sf_server_$L.log; then
  URL=http://127.0.0.1:8775 MODEL=q9 TOK=$SRC OUT=$R/q9_sf_${L}_speed.json $FP $Q9/eval/speed_bench_any.py
  $FP $FORGE/scripts/m6_compare_bench.py --url http://127.0.0.1:8775/v1 --model q9 --tokenizer $SRC --ctx 8192,16384 --label q9_sf_$L --power-ms 1000 --out $R/q9_sf_${L}_power.json
  cd $Q && $QP gen.py --url http://127.0.0.1:8775/v1 --model q9 --out q9_sf_$L.jsonl
  $QP grade.py q9_ane_df_h96k_full.jsonl q9_sf_$L.jsonl > q9_grade_sf_$L.txt 2>&1
else echo SERVER_NOT_UP; fi
pkill -f "qwen38_server.py.*--port 8775"; sleep 5
mv $Q9_WORK/logs/q9_servefull.busy $Q9_WORK/logs/q9_servefull.done
echo SF_DONE
