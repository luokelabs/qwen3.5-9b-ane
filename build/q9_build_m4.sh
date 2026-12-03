#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# M4 (H16) variant of q9_build_v16.sh. The M4 ANE compiler rejects parts of the M6 graph (docs/m4/M4-ane-port.md);
# this build writes the weights in forms it accepts:
#   GDN_CM=1          DeltaNet conv rows channel-major (1, cdim, 1, P + 3): no 2-D (cdim, T) reshape / transpose
#   QCONV_SCALE=dw    per-channel scale after a LUT conv as a depthwise 1x1 conv instead of a broadcast mul
#                     (folding it into per-row LUTs instead is exact but ~4x slower on the ANE)
#   ATT_INT8MM=s8,s8b INT8 score pairs, no FP8 (the M4 compiler fails on the FP8 sm8 / pvf8 pairs)
#   HAD_BMM=shared    online block Hadamard (MLP rin / rmid) as signs (depthwise 1x1) + one shared H_1024 matmul instead
#                     of a grouped 1x1 conv (1024-channel groups), which the M4 compiler rejects.
#                     HAD_BMM=1 (one FP16 matrix per block) also compiles but is ~20% slower and doubles wired memory
# The export differs from the M6 one too: 8-bit weights run ~3.5x slower than LUT4 on the M4 ANE, so layers 8-15 are
# LUT6 instead of INT8, and the layer-0 GatedDeltaNet mixer (bf16 in the GPTQ export) is LUT6 as well:
#   L0MIX=1 $FORGE_PY quant/patch_lut6.py <mix128 export> <mix128 export>_l6l8_15_l0m6 8-15 -
# GDN_CM, QCONV_SCALE and HAD_BMM need forge patches 0004-0005; FORGE must point at a checkout with them (checked below).
# usage: q9_build_m4.sh <export dir> [VAR=value ...]   -> $Q9_MODELS/qwen35-9b-ane/m4/<export name>_kvv8
#        COMPILE=1 also compiles it for this Mac (on an M4 set COREAI_ALLOW_PRE_M5=1, forge patch 0006).
set -o pipefail
EXP=$1; shift
SRC=$Q9_MODELS/qwen3.5-9b; OUTROOT=${OUTROOT:-$Q9_MODELS/qwen35-9b-ane/m4}; FG=$FORGE
BUILD=$OUTROOT/$(basename $EXP)_kvv8
grep -q '"shared", "conv"' $FG/coreai/qwen38_coreai_build.py || { echo "FORGE=$FG lacks the q9-m4 patch (GDN_CM / QCONV_SCALE / HAD_BMM)"; exit 1; }
echo "q9 m4 build $(basename $EXP) $(date "+%F %T")" > $Q9_WORK/logs/q9_build_m4.busy
cd $FG/coreai || exit 1
env MODEL=$SRC EXPORT_DIR=$EXP OUT=$OUTROOT EMBED_NPY=$SRC/embed_tokens_fp16.npy \
  SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 GDN_FAST=1 GDN_CM=1 QCONV_SCALE=dw HAD_BMM=shared ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 \
  ATT_INT8MM=s8,s8b ATT_S8_UNIT=0.25 ATT_S8B_UNIT=0.25 QCONV_INT8=1 KV_KEYS_T=1 \
  "$@" nice -n 5 $CONV_PY qwen38_coreai_build.py all --ctx 8192,16384 --pctx 8192,16384 \
  --kv-cache-dtype v8 2>&1 | grep -v "Cannot perform palettization"
rc=$?
# the runtime allocates the DeltaNet conv state from the manifest's GDN_CM: refuse a build without it
[ $rc = 0 ] && { grep -q '"GDN_CM": true' $BUILD/manifest.json && grep -q '"HAD_BMM": "shared"' $BUILD/manifest.json || { echo "manifest lacks GDN_CM / HAD_BMM"; rc=1; }; }
du -sh $BUILD
if [ $rc = 0 ] && [ "${COMPILE:-0}" = 1 ]; then
  cd $FG && $FORGE_PY forge.py compile --build "$BUILD" 2>&1 | grep -v "so far"; rc=$?
fi
echo "BUILD_EXIT $rc $BUILD $(date "+%F %T")"
rm -f $Q9_WORK/logs/q9_build_m4.busy
