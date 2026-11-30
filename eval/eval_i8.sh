#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# INT8 layers 8-15 target vs the current default: speed (speed_bench_any + zh 40 greedy with power), CMMLU 335, 160 q, zh writing
FP=$FORGE_PY; Q=$Q9_WORK/quality; QP=$QUAL_PY; R=$Q9_WORK/results; SRC=$Q9_MODELS/qwen3.5-9b
B="$FP $Q9/eval/bounds_bench.py"; U=http://127.0.0.1:8775
netstat -an | grep -E "\.8775 .*LISTEN" && { echo PORT_BUSY; exit 1; }
echo "q9 eval i8 $(date "+%F %T")" > $Q9_WORK/logs/q9_evali8.busy
run() {  # label, full(1/0), extra env
  L=$1; FULL=$2; shift 2
  env "$@" $Q9/runtime/serve_q9.sh 16384 > $Q9_WORK/logs/q9_ev_$L.log 2>&1 &
  for i in $(seq 1 120); do grep -q "serving OpenAI API" $Q9_WORK/logs/q9_ev_$L.log && break; sleep 5; done
  grep -q "serving OpenAI API" $Q9_WORK/logs/q9_ev_$L.log || { echo "SERVER_NOT_UP $L"; tail -5 $Q9_WORK/logs/q9_ev_$L.log; return; }
  echo "== $L speed $(date +%T)"
  URL=$U MODEL=q9 TOK=$SRC OUT=$R/q9_sf_${L}_speed.json $FP $Q9/eval/speed_bench_any.py > /dev/null 2>&1
  $B $U/v1 q9 $L greedy 2>&1 | grep "^\["
  if [ $FULL = 1 ]; then
    echo "== $L quality $(date +%T)"
    $B $U/v1 q9 $L cmmlu 2>&1 | grep "^\["
    (cd $Q && $QP gen.py --url $U/v1 --model q9 --out q9_sf_$L.jsonl > /dev/null 2>&1; $QP grade.py q9_sf_vk.jsonl q9_sf_$L.jsonl > q9_grade_sf_$L.txt 2>&1; sed -n 2p q9_grade_sf_$L.txt | cut -c1-260)
    $B $U/v1 q9 $L write 2>&1 | grep "^\["
  fi
  pkill -f "qwen38_server.py.*--port 8775"; sleep 8
}
run i8 1 BUILD=$Q9_MODELS/qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_i8l8_15b_kvv8
run base 0
rm -f $Q9_WORK/logs/q9_evali8.busy; echo EVAL_DONE
