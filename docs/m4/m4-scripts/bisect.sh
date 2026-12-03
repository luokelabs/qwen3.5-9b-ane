#!/bin/bash
# usage: bisect.sh PKG  -> finds first non-constant op index whose prefix fails ANE compile
S=${Q9_SCRATCH:-$HOME/q9-work/scratch}; PY="${FORGE_DIR:-$HOME/forge-9b}/.venv/bin/python -I"; P=$1
cd /tmp; n=$($PY $S/trunc.py $P /dev/null -1); lo=0; hi=$((n-1)); echo "ops $n"
test_n() { rm -rf "$S/fn/tr.aimodel"; $PY $S/trunc.py $P $S/fn/tr.aimodel $1 >$S/fn/tr.log 2>&1 || { echo "trunc err $1"; tail -3 $S/fn/tr.log; return 2; }
  head -1 $S/fn/tr.log; r=$($PY $S/ane_load.py $S/fn/tr.aimodel 2>&1); echo "$r" | grep -q "conversion failed\|ANECCompile() FAILED" && return 1; echo "$r" | grep -q LOADED && return 0; echo "$r" | tail -2; return 2; }
while [ $lo -lt $hi ]; do mid=$(((lo+hi)/2)); test_n $mid; rc=$?; echo "  n=$mid rc=$rc"; if [ $rc = 1 ]; then hi=$mid; else lo=$((mid+1)); fi; done
echo "FIRST_FAIL $lo"; $PY $S/trunc.py $P $S/fn/tr.aimodel $lo | head -1
