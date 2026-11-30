. "$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/env.sh"
# environment shared by the MTP build and reference check (numerics = the q9 target build)
export MODEL=$Q9_MODELS/qwen3.5-9b EXPORT_DIR=$Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128 \
  EMBED_NPY=$Q9_MODELS/qwen3.5-9b/embed_tokens_fp16.npy SILU=tanh MLP_SILU=tanh GDN_SQ=16 GDN_SV=64 MLP_DS=1 \
  GDN_FAST=1 ATT_BLOCK=2048 ATT_BLOCK_PREFILL=4096 QCONV_INT8=0 KV_KEYS_T=1 \
  MTP_EXPORT=$Q9_WORK/mtp_export_gptq OUT=$Q9_MODELS/qwen35-9b-ane/mtp W=8192
