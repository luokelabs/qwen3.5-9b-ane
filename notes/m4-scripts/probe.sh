#!/bin/bash
# probe.sh NAME LAYER [ENV=VAL ...]: build one layer's v8_8k entry with the release numerics + overrides, then load on ANE
N=$1; L=$2; shift 2
OUTP=$HOME/q9-work/probe/$N.aimodel
cd $HOME/forge-9b/coreai || exit 1
env SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 GDN_FAST=1 ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 \
  ATT_INT8MM=s8,s8b,sm8,pvf8 ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 ATT_PF8_UNIT=0.015625 QCONV_INT8=1 KV_KEYS_T=1 \
  COREAI_ALLOW_PRE_M5=1 GDN_P=16 VERIFY_ROWS=8,16 "$@" nice -n 5 ../.venv-conv/bin/python -W ignore m4_probe.py $L $OUTP $PROBE_ARGS 2>&1 | grep -v "Cannot perform palettization" | grep -E "probe|saved|Error|error" | tail -5
[ -d $OUTP ] || { echo "$N BUILD_FAIL"; exit 1; }
export COREAI_ALLOW_PRE_M5=1
echo "$N $(bash $HOME/q9-work/scratch/fresh_load.sh $OUTP) $(bash $HOME/q9-work/scratch/regions.sh $OUTP)"
