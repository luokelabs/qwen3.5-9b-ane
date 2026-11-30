#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# GDN_P=16, verify entries v8 + v16 (q9 patch); otherwise = q9_build_taps.sh. Build + compile the Core AI ANE package of original Qwen3.5-9B from a GPTQ export, numerics = Ornith-1.5-9B-LUT4-M6-ANE.
# usage: q9_build.sh <export dir> [TAPS=...]   -> $Q9_MODELS/qwen35-9b-ane/<export name>_kvv8
set -o pipefail
# QCONV_INT8=1 (default) keeps INT8 matrices as INT8 constants (needed for the INT8 layers 8-15 target, 4.8 GB);
# the earlier LUT4-only target was built with QCONV_INT8=0 (k/v INT8 expanded to fp16, 4.0 GB).
EXP=$1; shift
SRC=$Q9_MODELS/qwen3.5-9b; OUTROOT=$Q9_MODELS/qwen35-9b-ane/dflash_v16; FG=$FORGE
echo "q9 build $(basename $EXP) $(date "+%F %T")" > $Q9_WORK/logs/q9_build_v16.busy
cd $FG/coreai || exit 1
env MODEL=$SRC EXPORT_DIR=$EXP OUT=$OUTROOT EMBED_NPY=$SRC/embed_tokens_fp16.npy \
  SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 GDN_FAST=1 ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 \
  ATT_INT8MM=s8,s8b,sm8,pvf8 ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 ATT_PF8_UNIT=0.015625 QCONV_INT8=${QCONV_INT8:-1} KV_KEYS_T=1 \
  "$@" nice -n 5 $CONV_PY qwen38_coreai_build.py all --ctx 8192,16384 --pctx 8192,16384 \
  --kv-cache-dtype v8 2>&1 | grep -v "Cannot perform palettization"
rc=$?
BUILD=$OUTROOT/$(basename $EXP)_kvv8; du -sh $BUILD
if [ $rc = 0 ] && [ -f $BUILD/manifest.json ]; then
  cd $FG && $FORGE_PY forge.py compile --build "$BUILD" 2>&1 | grep -v "so far"; rc=$?
fi
echo "BUILD_EXIT $rc $BUILD $(date "+%F %T")"
rm -f $Q9_WORK/logs/q9_build_v16.busy
[ $rc = 0 ] && touch $Q9_WORK/logs/q9_build_v16.done
