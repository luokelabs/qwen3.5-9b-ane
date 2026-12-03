#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# Recommended ANE serving config for original Qwen3.5-9B on M6 (2026-11-25): q9 GPTQ LUT4 target built with the DFlash
# taps (layers 1,5,...,29) + z-lab/Qwen3.5-9B-DFlash drafter (LUT4 RTN, 98304-row subset head, 7 drafts per cycle).
# OpenAI API on 127.0.0.1:${PORT:-8775}. usage: serve_q9.sh [ctx=16384]   (previous MTP config: serve_q9_mtp.sh)
# 2026-11-26 (results 3.25): target rebuilt with GDN_P=16 + 8- and 16-row verify, drafter block 16 (15 drafts);
# the server verifies 8 or 16 rows per cycle by recent acceptance (DF_ROWS=adaptive, DF_ADAPT=3). Previous config:
# BUILD=$Q9_MODELS/qwen35-9b-ane/dflash/q9_lut4_gptq_aw_asym_mix128_kvv8 DF=$Q9_MODELS/qwen35-9b-ane/dflash/dflash_lut4_h98304.aimodel
# HF_DIR=<local copy of luokelabs/Qwen3.5-9B-CoreAI-ANE>: serve the prebuilt release (no checkpoint, GPTQ or build needed)
# M4=1: the M4 (H16) target (build/q9_build_m4.sh; HF_DIR/target_m4 in the release), pre-M5 SoCs allowed (forge patch
# 0006), PP=0 by default: on an M4 the pipelined prefill is 7-11% slower at 2.8x the energy (docs/m4/M4-RESULTS.md)
if [ "${M4:-0}" = 1 ]; then
  export COREAI_ALLOW_PRE_M5=1; PP=${PP:-0}
  [ -n "$HF_DIR" ] && BUILD=${BUILD:-$HF_DIR/target_m4}
  BUILD=${BUILD:-$Q9_MODELS/qwen35-9b-ane/m4/q9_lut4_gptq_aw_asym_mix128_l6l8_15_l0m6_kvv8}
fi
if [ -n "$HF_DIR" ]; then
  SRC=$HF_DIR
  # the M6 target is target_m6/ since 2026-12-03 (target/ in older downloads)
  [ -z "$BUILD" ] && { BUILD=$HF_DIR/target_m6; [ -d "$BUILD" ] || BUILD=$HF_DIR/target; }
  DF=${DF:-$HF_DIR/dflash/dflash_lut4_h98304_kdq2t16_vk.aimodel}
  HY_MTP=${HY_MTP-$HF_DIR/mtp/mtp_lut4_h32768_vk.aimodel}; export PP_WEIGHTS=${PP_WEIGHTS:-$HF_DIR/gpu_half}
  # the release ships the GPU half packed (1.6 GB); rebuild the exact fp16 weights (6.7 GB, ~10 s) on first use
  if [ "${PP:-1}" = 1 ] && [ ! -d "$PP_WEIGHTS" ]; then
    $FORGE_PY $Q9/runtime/gh_unpack.py $HF_DIR/gh_packed "$PP_WEIGHTS" >&2 || exit 1
  fi
fi
SRC=${SRC:-$Q9_MODELS/qwen3.5-9b}; BUILD=${BUILD:-$Q9_MODELS/qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_i8l8_15b_kvv8}
# 2026-11-30 (results 3.39): target layers 8-15 INT8 per-channel (rest LUT4): CMMLU 76.4% -> 81.5% (= bf16 / GPU 4-bit),
# decode -2..-10%. Previous LUT4-only target: BUILD=$Q9_MODELS/qwen35-9b-ane/dflash_v16/q9_lut4_gptq_aw_asym_mix128_kvv8
# PREFIX_SNAP=512: DeltaNet snapshot every 512 prompt tokens (max 16, 33 MB each): a new question after the same
# document reuses all but <512 tokens (results 3.22; PREFIX_SNAP=0 turns it off)
# STASH_MB=3072: up to 3 GB of other conversations (KV rows + snapshots + drafter ring) kept in RAM and swapped back in
# ~10 ms when a later prompt matches one (results 3.23; STASH_MB=0 turns it off)
# DF=...h98304_ft3.aimodel (block 8, use with the previous BUILD): LoRA fine-tuned on self-generated zh/prose (+4% zh/prose, -2.5% long code; results 3.19)
# DF=...h98304_t16.aimodel: previous default (base z-lab drafter, block 16)
# default since 2026-11-29: kdq2t16 = KD from the exact ANE target on zh/en/code + structured data (results 3.34)
DF=${DF:-$Q9_MODELS/qwen35-9b-ane/dflash/dflash_lut4_h98304_kdq2t16_vk.aimodel}
# pipelined prefill (3.31): prompts with >= PP_MIN (1024) new tokens prefill layers 16-31 on the GPU alongside the ANE
# (+30-45% prefill, ~1/3 shorter TTFT at 8K-16K, +25% prefill J/token, quality level); PP=0 turns it off
# hybrid (3.28): + the MTP head for low-acceptance text (zh); HY_MTP= (empty) turns it off
# HY_THR 0.9 -> 0.6 on 2026-11-29 with kdq2t16 (results 3.35: structured +3.5%, zh flat)
# 2026-11-30: DFlash + MTP head subsets re-ranked by ANE-teacher argmax frequency (_vk, results 3.36: zh +13%)
HY_MTP=${HY_MTP-$Q9_MODELS/qwen35-9b-ane/mtp/mtp_lut4_h32768_vk.aimodel}
# other ANE work / low disk can evict compiled programs while the Core AI cache entry stays (nilError at load):
# evict and recompile stale entries of these packages first
$FORGE_PY $Q9/build/fix_mtp_cache.py $BUILD/*.aimodel $DF $HY_MTP 2>&1 | grep -E "evicted|FAIL" >&2
# pipelined prefill imports mlx: from the forge venv if it has it, else from $MLX_PY's site-packages
[ "${PP:-1}" = 1 ] && ! $FORGE_PY -c 'import mlx.core' 2>/dev/null && export MLX_SITE=${MLX_SITE:-$($MLX_PY -c 'import mlx.core, os; print(os.path.dirname(os.path.dirname(mlx.core.__file__)))')}
cd $FORGE
exec env MTP_DRAFTER_DIR=$Q9/runtime MODEL=$SRC SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 MLP_DS_DYN=0 V3_KV_IN=1 V3_PREFILL=0 \
  EMBED_NPY=$SRC/embed_tokens_fp16.npy RUNTIME=coreai RESET_CLEAR_KV=1 DRAFT_GAP_MS=0 HY_MTP=$HY_MTP MTP_ADAPT=${MTP_ADAPT:-1} HY_THR=${HY_THR:-0.6} PREFIX_SNAP=${PREFIX_SNAP:-512} PREFIX_SNAP_MAX=${PREFIX_SNAP_MAX:-16} STASH_MB=${STASH_MB:-3072} PP=${PP:-1} PP_MIN=${PP_MIN:-1024} PP_S=${PP_S:-16} PP_R=${PP_R:-512} \
  $FORGE_PY scripts/qwen38_server.py --hf $SRC --model-dir $BUILD --ctx ${1:-16384} --host 127.0.0.1 \
  --port ${PORT:-8775} --runtime coreai --kv-cache-dtype auto --dflash $DF
