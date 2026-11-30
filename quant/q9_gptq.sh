#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# GPTQ LUT4 export of original Qwen3.5-9B (HF c202236) with forge-9b (upstream 703131e + fork patches 0001/0002).
# Recipe = Ornith author's (LUT4 per-tensor + pcs for MLP / mixer / head, online basis, AW=1, layer-0 mixer bf16)
#        + our 0.8B findings (ASYM=1, 64 en WikiText + 64 zh-Wikipedia calibration rows; en-only collapses on Chinese).
set -u
TAG=${1:-q9_lut4_gptq_aw_asym_mix128}
cd $FORGE/scripts || exit 1
echo "q9 gptq $TAG $(date "+%F %T")" > $Q9_WORK/logs/q9_gptq.busy
env MODEL=$Q9_MODELS/qwen3.5-9b WIKI=$Q9_WORK/data/wiki OUT=$Q9_WORK/gptq TAG=$TAG \
  FORMAT="LUT4 per-tensor + pcs" METHOD=gptq BASIS=online MIXER="LUT4 per-tensor + pcs" KV_FMT="INT8 per-channel" \
  HEAD="LUT4 per-tensor + pcs" AW=1 ASYM=1 NCAL=128 CAL_MIX=$Q9/data/zh_cal_rows.npy:64 \
  PLAN=$Q9/quant/plan_l0mixer_bf16.json nice -n 5 ../.venv/bin/python -u qwen38_gptq_27b.py
rc=$?
echo "GPTQ_EXIT $rc $(date "+%F %T")"
rm -f $Q9_WORK/logs/q9_gptq.busy
[ $rc = 0 ] && touch $Q9_WORK/logs/q9_gptq.done
