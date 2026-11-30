# Paths for this repo. Every script sources this file; override any variable in your shell (or in env.local.sh) first.
Q9=${Q9:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}            # this repo
[ -f "$Q9/env.local.sh" ] && . "$Q9/env.local.sh"
export Q9
export Q9_MODELS=${Q9_MODELS:-$HOME/Models}      # HF checkpoints in, ANE builds out (see README: layout)
export Q9_WORK=${Q9_WORK:-$HOME/q9-work}         # exports, logs, results, quality outputs, KD data
export FORGE=${FORGE:-$HOME/forge-9b}            # anemll-forge checkout with patches/anemll-forge applied
export FORGE_PY=${FORGE_PY:-$FORGE/.venv/bin/python}      # forge venv (torch, coremltools, Core AI bridge)
export CONV_PY=${CONV_PY:-$FORGE_PY}             # Python used for the Core AI package builds
export MLX_PY=${MLX_PY:-python3}                 # MLX + mlx-lm (GPU baselines, KD training, qsens)
export QUAL_PY=${QUAL_PY:-$MLX_PY}               # quality grading (eval/quality)
export DFLASH_SRC=${DFLASH_SRC:-$HOME/dflash}    # z-lab DFlash source checkout (GPU baseline, reference checks)
export MACTOP=${MACTOP:-mactop}                  # power sampling for m6_compare_bench (see eval/power for SMC rails)
mkdir -p "$Q9_WORK/logs" "$Q9_WORK/results" "$Q9_WORK/quality" 2>/dev/null
