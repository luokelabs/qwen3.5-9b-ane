#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# M4 (H16) variant of q9_build_v16.sh. The M4 ANE compiler rejects parts of the M6 graph (notes/M4-ane-port.md on the
# notes/m4-port branch); this build changes only how the same weights are written:
#   GDN_CM=1          DeltaNet conv rows channel-major (1, cdim, 1, P + 3): no 2-D (cdim, T) reshape / transpose
#   QCONV_SCALE=dw    per-channel scale after a LUT conv as a depthwise 1x1 conv instead of a broadcast mul
#                     (folding it into per-row LUTs instead is exact but ~4x slower on the ANE)
#   ATT_INT8MM=s8,s8b INT8 score pairs, no FP8 (the M4 compiler fails on the FP8 sm8 / pvf8 pairs)
#   M4_LUT8=1         also turn every INT8 per-channel matrix (layers 8-15, k/v) into an exact per-row LUT8
#                     (build/m4/int8_to_lut8.py); default off: INT8 stays a constexpr_blockwise_shift_scale
# GDN_CM and QCONV_SCALE need the q9-m4 forge patch: FORGE must point at a checkout with it (checked below).
# usage: q9_build_m4.sh <export dir> [VAR=value ...]   -> $Q9_MODELS/qwen35-9b-ane/m4/<export name>_kvv8
#        COMPILE=1 also compiles it for this Mac (to check it on an M6 / M5).
set -o pipefail
EXP=$1; shift
SRC=$Q9_MODELS/qwen3.5-9b; OUTROOT=${OUTROOT:-$Q9_MODELS/qwen35-9b-ane/m4}; FG=$FORGE
BUILD=$OUTROOT/$(basename $EXP)_kvv8
grep -q QCONV_SCALE $FG/coreai/qwen38_coreai_build.py || { echo "FORGE=$FG lacks the q9-m4 patch (GDN_CM / QCONV_SCALE)"; exit 1; }
echo "q9 m4 build $(basename $EXP) $(date "+%F %T")" > $Q9_WORK/logs/q9_build_m4.busy
cd $FG/coreai || exit 1
env MODEL=$SRC EXPORT_DIR=$EXP OUT=$OUTROOT EMBED_NPY=$SRC/embed_tokens_fp16.npy \
  SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 GDN_FAST=1 GDN_CM=1 QCONV_SCALE=dw ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 \
  ATT_INT8MM=s8,s8b ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 QCONV_INT8=1 KV_KEYS_T=1 \
  "$@" nice -n 5 $CONV_PY qwen38_coreai_build.py all --ctx 8192,16384 --pctx 8192,16384 \
  --kv-cache-dtype v8 2>&1 | grep -v "Cannot perform palettization"
rc=$?
# the runtime allocates the DeltaNet conv state from the manifest's GDN_CM: refuse a build without it
[ $rc = 0 ] && { grep -q '"GDN_CM": true' $BUILD/manifest.json || { echo "manifest has no GDN_CM"; rc=1; }; }
if [ $rc = 0 ] && [ "${M4_LUT8:-0}" = 1 ]; then
  for m in $BUILD/chunk_*.aimodel; do
    tmp=${m%.aimodel}_m4tmp.aimodel
    FORGE_DIR=$FG $CONV_PY $Q9/build/m4/int8_to_lut8.py $m $tmp 1 2>&1 | grep -vE "^Torch version|not been tested"
    [ ${PIPESTATUS[0]} = 0 ] && [ -e $tmp ] || { rc=1; break; }
    rm -rf $m && mv $tmp $m
  done
fi
du -sh $BUILD
if [ $rc = 0 ] && [ "${COMPILE:-0}" = 1 ]; then
  cd $FG && $FORGE_PY forge.py compile --build "$BUILD" 2>&1 | grep -v "so far"; rc=$?
fi
echo "BUILD_EXIT $rc $BUILD $(date "+%F %T")"
rm -f $Q9_WORK/logs/q9_build_m4.busy
