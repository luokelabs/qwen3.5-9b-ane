#!/bin/bash
# round 2 (results 3.34): + 3000 synthetic structured + 1500 code prompts -> resume from runs/kdq/best (step 1500) on old+new feats
cd $Q9_WORK/kd
MG="env AVAIL_MODE=level WARN_OK_AVAIL_GB=8 $Q9/tools/memguard.sh"; MLXPY=$MLX_PY; FPY=$FORGE_PY
D=$Q9_MODELS/qwen35-9b-ane/dflash; T=kdq2t16; PKG=$D/dflash_lut4_h98304_$T.aimodel
busy() { echo "q9 kd2 $1 $(date "+%F %T")" > $Q9_WORK/logs/q9_kd.busy; echo "== $1 $(date +%T)"; }
fail() { echo "FAILED: $1"; mv $Q9_WORK/logs/q9_kd.busy $Q9_WORK/logs/q9_kd.failed; exit 3; }
busy gen
if ! grep -q GEN_DONE gen2.log 2>/dev/null; then
  GEN_MODEL=$Q9_WORK/kd/qt_model BS=144 MAXTOK=256 $MG kd_gen $MLXPY $Q9/distill/gen.py data/prompts_more.jsonl data/corpus2.jsonl >> gen2.log 2>&1
fi
grep -q GEN_DONE gen2.log || fail gen
echo "corpus2 $(wc -l < data/corpus2.jsonl) rows"
busy feats
[ -e data/feats2/FEATS_DONE ] || { SHARD=1000 $MG kd_feats $FPY $Q9/distill/kd_feats.py data/corpus2.jsonl data/feats2 2>&1 | grep -E "shard|DONE|Error|Trace"; }
[ $(ls data/feats2/shard_*.done 2>/dev/null | wc -l) -ge 5 ] && touch data/feats2/FEATS_DONE
[ -e data/feats2/FEATS_DONE ] || fail feats
echo "feats2 $(du -sh data/feats2 | cut -f1)"
busy train
for try in 1 2 3; do
  grep -q TRAIN_DONE runs/kdq2/train.log 2>/dev/null && break
  ST=0; B0=-1; E0=1; INIT=$Q9_WORK/kd/runs/kdq/best/model.safetensors
  if [ -e runs/kdq2/train.log ]; then  # resume after a kill: newest of best/last
    ST=$(grep -oE "(best [0-9.]+ step|last step) [0-9]+" runs/kdq2/train.log | tail -1 | grep -oE "[0-9]+$")
    B0=$(grep -oE "best [0-9.]+" runs/kdq2/train.log | tail -1 | cut -d" " -f2); E0=0
    grep -oE "(best [0-9.]+ step|last step) [0-9]+" runs/kdq2/train.log | tail -1 | grep -q last && INIT=runs/kdq2/last/model.safetensors || INIT=runs/kdq2/best/model.safetensors
    [ -n "$ST" ] || { ST=0; B0=-1; E0=1; INIT=$Q9_WORK/kd/runs/kdq/best/model.safetensors; }
    echo "resume try $try from step $ST ($INIT) best $B0"
  fi
  INIT=$INIT START=$ST BEST=$B0 EVAL0=$E0 HOLDN=0 OPT=adafactor EPOCHS=1 LR=3e-5 EVAL_EVERY=500 \
    $MG kd2_train $MLXPY $Q9/distill/kd_train.py data/feats:data/feats2 runs/kdq2 2>&1 | grep -E "^train|eval|best|last|DONE|Error|Trace|steps "
done
[ -e runs/kdq2/best/model.safetensors ] || fail train
busy build
if [ ! -e $PKG ]; then
  (cd $Q9/build; source mtp_env.sh; export W=2048 OUT=$D HEAD_N=98304 VOCAB_RANK=$Q9_WORK/vocab_rank.npy DT=16 \
    DRAFTER=$Q9_WORK/kd/runs/kdq2/best DFLASH_EXPORT=$Q9_WORK/kd/dflash_export_kdq2 TAG=_$T; mkdir -p $DFLASH_EXPORT
    $CONV_PY dflash_coreai_build.py 2>&1 | grep -E "^built|Error|Traceback")
fi
[ -e $PKG ] || fail build
rm -rf $Q9_WORK/kd/dflash_export_kdq2
# acceptance / speed benches of the new drafter: eval/run_q9_serve_full.sh with DF=$PKG (and HY_MTP= for DFlash only)
mv $Q9_WORK/logs/q9_kd.busy $Q9_WORK/logs/q9_kd.done
echo "KDQ2_PIPE_DONE $(date +%T)"
