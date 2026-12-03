#!/bin/bash
# regions.sh PKG: ANE / GPU region counts in the package's Core AI compile cache entry
h=$(xxd -p "$1/main.hash" | tr -d '\n'); f=$(ls "$HOME"/Library/Caches/coreai-cache/*/python*/"$h"/*/model.aimodelx/main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/specialized_model_0.mpsgraph 2>/dev/null | head -1)
[ -n "$f" ] || { echo "regions=none"; exit; }
echo "ane_regions=$(strings "$f" | grep -c '^ANE_region_\|ANE_region_') gpu_regions=$(strings "$f" | grep -c 'GPU_region_')"
