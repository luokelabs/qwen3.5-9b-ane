#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# same-period aligned comparison: ANE INT8 build 8K/16K power, then GPU + DFlash (b5, 4-bit draft): speed bench, 8K/16K power, zh 40 greedy
SRC=$Q9_MODELS/qwen3.5-9b; R=$Q9_WORK/results; FP=$FORGE_PY
BUILD=$Q9_MODELS/qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_i8l8_15b_kvv8 $Q9/eval/pwr.sh i8 2>&1 | grep -E "decode|J/tok|PWR_DONE" | tail -8
for p in 8775 8766; do netstat -an | grep -E "\.$p .*LISTEN" && { echo PORT_BUSY $p; exit 1; }; done
echo "q9 gpu dflash align $(date '+%F %T')" > $Q9_WORK/logs/q9_gpudf.busy
$MLX_PY $Q9/eval/gpu_df_server.py --block 5 --draft-bits 4 > $Q9_WORK/logs/q9_gpudf_server_align.log 2>&1 &
for i in $(seq 1 60); do grep -q "serving OpenAI API" $Q9_WORK/logs/q9_gpudf_server_align.log && break; sleep 5; done
URL=http://127.0.0.1:8766 MODEL=q9-gpu TOK=$SRC OUT=$R/q9_gpu_df_align_speed.json $FP $Q9/eval/speed_bench_any.py > /dev/null 2>&1
$FP $FORGE/scripts/m6_compare_bench.py --url http://127.0.0.1:8766/v1 --model q9-gpu --tokenizer $SRC --ctx 8192,16384 --label q9_gpu_df_align --power-ms 1000 --out $R/q9_gpu_df_align_power.json > /dev/null 2>&1
$FP $Q9/eval/bounds_bench.py http://127.0.0.1:8766/v1 q9-gpu gpudf greedy 2>&1 | grep "^\["
pkill -f "gpu_df_server.py"; sleep 5; rm -f $Q9_WORK/logs/q9_gpudf.busy; echo ALIGN_DONE
