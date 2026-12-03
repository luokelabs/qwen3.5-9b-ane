#!/bin/bash
# fresh_load.sh PKG : evict this package's Core AI cache entry, then load on ANE; prints ANE error count + result
S=${Q9_SCRATCH:-$HOME/q9-work/scratch}
h=$(xxd -p "$1/main.hash" | tr -d '\n'); [ ${#h} -ge 32 ] && for e in "$HOME"/Library/Caches/coreai-cache/*/python/"$h"; do [ -d "$e" ] && rm -rf "${e:?}"; done
r=$(cd /tmp && "${FORGE_DIR:-$HOME/forge-9b}"/.venv/bin/python -I $S/ane_load.py "$1" 2>&1)
echo "mode=${MPSGRAPH_ANE_BONDED_COMPILE_MODE:-unset} $(basename $1): ane_err=$(echo "$r" | grep -c 'ANECCompile() FAILED') $(echo "$r" | grep -E 'LOADED|FAIL ' | cut -c1-90)"
