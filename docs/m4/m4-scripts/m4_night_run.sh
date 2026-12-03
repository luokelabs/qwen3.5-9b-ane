#!/bin/bash
# M4 overnight round, same tests as the M6 RESULTS.md. usage: m4_night_run.sh [HH:MM start, default now]
# Waits for the start time, then for a quiet machine (CPU idle >= 85% and Spotlight < 15% for 3 checks, max 60 min).
# Groups (one at a time):
#   A  ANE v5 PP=0: short prompts + 8K/16K (speed_bench_any), power 8K/16K (m6_compare_bench), zh 40 greedy/sample/think
#   B  ANE v5 PP=1: short prompts + 8K/16K, power 8K/16K (pipelined prefill: layers 16-31 on the GPU)
#   C  GPU + DFlash (gpu_df_server, greedy only): short prompts + 8K/16K, power, zh 40 greedy
#   D  GPU plain: gpu_df_server --plain for short prompts + 8K/16K, power, zh 40 greedy; mlx_lm.server for sample/think
Q9=${Q9:-$HOME/qwen3.5-9b-ane}; . $Q9/env.sh; S=$HOME/q9-work/scratch
HF=$HOME/Models/Qwen3.5-9B-ane-16k-research; T=$HOME/Models/q9-ane-m4-test/target
GM="$HOME/Library/Application Support/luoke-core/models/Qwen3.5-9B-4bit"
R=$HOME/q9-work/results; L=$HOME/q9-work/logs; FP=$FORGE_PY
mdscpu() { ps -Ao pcpu,comm | awk '/mds/ {s+=$1} END {print s+0}'; }
cpuidle() { top -l 2 -n 0 -s 2 | awk '/CPU usage/ {v=$7} END {sub("%","",v); print v+0}'; }
snap() { echo "--- $1 $(date '+%F %T') load $(sysctl -n vm.loadavg) mds=$(mdscpu) cpu_idle=$(cpuidle)%"; ps -Ao pcpu,comm -r | sed -n 2,6p | cut -c1-110; }
quiet() { ok=0; for i in $(seq 1 360); do
    if awk "BEGIN{exit !($(mdscpu)<15 && $(cpuidle)>=85)}"; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 3 ] && return 0; sleep 8; done; echo "WARN: machine not quiet after 60 min, running anyway"; }
up() { for i in $(seq 1 300); do grep -q "serving OpenAI\|Traceback" "$1" && return 0; sleep 2; done; echo "SERVER_FAIL $1"; tail -20 "$1"; return 1; }
upm() { for i in $(seq 1 150); do curl -s -m 2 127.0.0.1:$1/v1/models >/dev/null && return 0; sleep 2; done; echo "SERVER_FAIL mlx_lm $1"; return 1; }
speed() { URL=http://127.0.0.1:$2 MODEL=${3:-q9} TOK=$HF OUT=$R/$1_speed.json $FP $Q9/eval/speed_bench_any.py 2>&1 | grep -E "^\[|saved"; }
power() { $FP $FORGE/scripts/m6_compare_bench.py --url http://127.0.0.1:$2/v1 --model ${3:-q9} --tokenizer $HF --ctx 8192,16384 --label $1 --power-ms 1000 --out $R/$1_power.json 2>&1 | grep "^\[$1\]"; }
bnd() { (cd $Q9/eval && $FP bounds_bench.py http://127.0.0.1:$2/v1 ${4:-q9} $1 $3 2>&1 | grep "^\[$1\]"); }
ane_up() { (cd $Q9 && HF_DIR=$HF BUILD=$T PP=$1 bash $S/serve_m4.sh 16384 > $2 2>&1) & up $2; }
ane_down() { pkill -f "qwen38_server.py.*q9-ane-m4-test"; sleep 30; }
gpu_down() { pkill -f "gpu_df_server.py|mlx_lm server"; sleep 30; }

if [ -n "$1" ]; then now=$(date +%s); at=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%F) $1" +%s); [ $at -le $now ] && at=$((at+86400))
  echo "waiting until $(date -r $at '+%F %T')"; while [ $(date +%s) -lt $at ]; do sleep 60; done; fi
caffeinate -i -w $$ &
snap start; quiet; snap quiet

lab=m4_ane_v5n_pp0; echo "=== A $lab"; quiet; snap A
if ane_up 0 $L/${lab}_server.log; then speed $lab 8775; power $lab 8775; for t in greedy sample think; do bnd $lab 8775 $t; done; fi; ane_down

lab=m4_ane_v5n_pp1; echo "=== B $lab"; quiet; snap B
if ane_up 1 $L/${lab}_server.log; then speed $lab 8775; power $lab 8775; fi; ane_down

lab=m4_gpu_dflash_n; echo "=== C $lab"; quiet; snap C
$MLX_PY $Q9/eval/gpu_df_server.py --model "$GM" --port 8766 > $L/${lab}_server.log 2>&1 &
if up $L/${lab}_server.log; then speed $lab 8766; power $lab 8766; bnd $lab 8766 greedy; fi; gpu_down

lab=m4_gpu_plain_n; echo "=== D $lab"; quiet; snap D
$MLX_PY $Q9/eval/gpu_df_server.py --model "$GM" --plain --port 8766 > $L/${lab}_server.log 2>&1 &
if up $L/${lab}_server.log; then speed $lab 8766; power $lab 8766; bnd $lab 8766 greedy; fi; gpu_down
quiet; snap D2
$MLX_PY -m mlx_lm server --model "$GM" --port 8766 > $L/${lab}_mlxlm_server.log 2>&1 &
if upm 8766; then for t in sample think; do bnd $lab 8766 $t default_model; done; fi; gpu_down

snap end; echo "ALL_DONE $(date '+%F %T')"
