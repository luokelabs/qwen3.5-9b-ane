# Qwen3.5-9B on the Apple Neural Engine

Scripts to run the original [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) on the ANE of an M6 Mac mini (and,
with a variant build, an M4 Mac mini), with speculative decoding, and to measure it against MLX on the GPU at matched quality. The model is not distilled or
fine-tuned. Only the target's weights are quantized, and greedy output is the target's own.

Full write-up and results: [Qwen3.5-9B reaches 148 tok/s on the Apple ANE](https://luoke.ai/blog/qwen35-9b-ane?utm_source=github&utm_medium=referral)

Built on [anemll-forge](https://github.com/Anemll/anemll-forge) (MIT). Our changes to it are in
`patches/anemll-forge/`. Prebuilt weights (9.3 GB) are at
[luokelabs/Qwen3.5-9B-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3.5-9B-CoreAI-ANE); see
[Prebuilt weights](#prebuilt-weights). Everything can also be rebuilt from the public checkpoints.

## What is in the build

- **Target.** GPTQ LUT4 (one 16-entry table per matrix plus a per-row scale) with an online block-Hadamard basis.
  Calibration is 64 WikiText + 64 Chinese Wikipedia rows. The layer-0 mixer stays bf16. **Layers 8–15 are INT8
  per-channel.** LUT4 there cost ~5 CMMLU points; see `RESULTS.md`. Size 4.8 GB, contexts 8K and 16K.
- **Drafters.**
  - The z-lab DFlash drafter (LUT4, 98,304-row head subset, block 16), knowledge-distilled from the exact ANE target.
  - The model's own MTP head (LUT4, 32,768-row head subset).
  - The server picks one per cycle by recent acceptance (`HY_THR`) and verifies 8 or 16 rows.
- **Server.** anemll-forge's OpenAI-compatible server with our patches:
  - DFlash / MTP / hybrid drafting.
  - 8/16-row verify.
  - DeltaNet prefix snapshots.
  - A RAM stash of other conversations.
  - Optional ANE + GPU layer-pipelined prefill.
  - A streaming fix for split UTF-8 characters.

## Results (M6 Mac mini, greedy, thinking off, same harness for all columns)

| | ANE (this repo) | GPU MLX 4-bit + DFlash | GPU MLX 4-bit |
|---|---|---|---|
| Chinese chat, 40 prompts: tok/s | 40.7 | 38.3 | 30.8 |
| Chinese chat: J/token (whole machine) | 0.47 | 1.10 | 0.78 |
| code / JSON, short prompts: tok/s | 135 / 160 | 96 / 103 | ~32 |
| English prose, short prompts: tok/s | 37.3 | 46.3 | ~32 |
| decode after 8K / 16K prompt: tok/s | 143–148 / 137–141 | 65–76 / 56–66 | 29.5 / 27.9 |
| decode after 8K / 16K: J/token | 0.14 / 0.15 | 0.55–0.65 / 0.61–0.73 | 0.79 / 0.86 |
| prefill 8K / 16K: tok/s | 1157 / 1127 | 1130 / 1050 | 1027 / 996 |
| CMMLU (335 q) | 81.5% | 81.5% | 81.5% (bf16: 81.5%) |
| MMLU (285 q, GPU simulation of the ANE weights) | 76.1% | | (bf16: 76.5%) |

Long-context decode is about **2.2× the GPU + DFlash speed (1.9–2.5× over 4 runs each) at 72–80% less energy per token**. Ranges are across runs: the bench puts a random nonce in each prompt, so speculative acceptance varies a little.

Sampling and thinking mode (no GPU drafter exists for these): against the GPU without a drafter, the ANE is 21% faster with sampling and 63% faster in thinking mode, at 35% / 51% less energy per token.

Energy is the whole machine (mactop), with idle included; net-of-idle numbers are in `RESULTS.md`. That file also has
the method, the quality checks (IFEval, HumanEval+, blind Chinese writing), the per-rail power and the limits.

### M4

The M4 (H16) ANE compiler rejects parts of the M6 graph, and 8-bit weights run ~3.5× slower than LUT4 there. The M4
target writes the graph in forms H16 accepts and uses LUT6 for layers 8–15 and the layer-0 mixer; it is 4.2 GB, scores
80.3% on CMMLU-335 (M6 target 81.5%) and on an M4 Mac mini gives:

| M4 Mac mini | ANE (M4 target) | GPU MLX 4-bit + DFlash | GPU MLX 4-bit |
|---|---|---|---|
| Chinese chat, 40 prompts: tok/s | 18.8 | 23.3 | 21.3 |
| code / JSON, short prompts: tok/s | 72.9 / 78.8 | 62.4 / 64.0 | ~21.5 |
| decode after 8K / 16K prompt: tok/s | 68.2 / 67.0 | 44.2 / 32.5 | 20.1 / 19.2 |
| decode after 8K: J/token (whole machine) | 0.21 | 0.75 | 1.52 |
| prefill 8K / 16K: tok/s | 419 / 416 | 223 / 209 | 223 / 209 |

On an M4 the ANE is the better choice for long context and structured output, and the GPU for short Chinese chat and
English prose. Details are in `RESULTS.md` and `docs/m4/`.

## Requirements

- Apple Silicon Mac with the Core AI runtime (macOS 27). Measured on an M6 Mac mini (macOS 27.0.1) and an M4 Mac mini
  (macOS 27.2.1). M4 needs its own target (see [M4](#m4)); M5 and other chips are untested.
- ~60 GB free disk for checkpoints, exports, builds and the GPU copy used by pipelined prefill. Measured with 32 GB RAM.
- Python environments:
  - anemll-forge's venv (torch, coremltools, Core AI bridge). This is `FORGE_PY`.
  - An MLX env with `mlx`, `mlx-lm`, `transformers`, `pyarrow`. This is `MLX_PY`, used for the GPU baselines, KD and
    `qsens.py`.
  - `evalplus` for HumanEval+.

## Setup

```bash
git clone <this repo> q9 && cd q9
cp /dev/null env.local.sh   # optional: put your own Q9_MODELS / Q9_WORK / FORGE / MLX_PY here (see env.sh)
. ./env.sh

git clone https://github.com/Anemll/anemll-forge.git "$FORGE"
git -C "$FORGE" checkout -b q9 703131e
git -C "$FORGE" am "$Q9"/patches/anemll-forge/*.patch
# then set up anemll-forge's venv as its README describes
```

### Prebuilt weights

```bash
hf download luokelabs/Qwen3.5-9B-CoreAI-ANE --local-dir "$Q9_MODELS/Qwen3.5-9B-CoreAI-ANE"
HF_DIR="$Q9_MODELS/Qwen3.5-9B-CoreAI-ANE" runtime/serve_q9.sh 16384
```

On an M4, serve the M4 target instead (`target_m4/`, see [M4](#m4)):

```bash
M4=1 HF_DIR="$Q9_MODELS/Qwen3.5-9B-CoreAI-ANE" runtime/serve_q9.sh 16384
```

To download only one target, add `--exclude "target_m4/*"` (M6) or `--exclude "target_m6/*" --exclude "gh_packed/*"` (M4)
to `hf download`.

This needs no checkpoint, GPTQ or build. The first load compiles the Core AI packages for your Mac. The GPU half of
the pipelined prefill ships packed (4-bit indices, 1.6 GB); on first start `runtime/gh_unpack.py` rebuilds the exact
fp16 weights (6.7 GB, about 10 s) into `$HF_DIR/gpu_half`, so the download folder must be writable. `PP=0` skips it.

### Building from the checkpoints

```bash
hf download Qwen/Qwen3.5-9B --local-dir "$Q9_MODELS/qwen3.5-9b"
hf download z-lab/Qwen3.5-9B-DFlash --local-dir "$Q9_MODELS/qwen35-9b-dflash"
```

anemll-forge writes `embed_tokens_fp16.npy` for a checkpoint. The scripts expect it at
`$Q9_MODELS/qwen3.5-9b/embed_tokens_fp16.npy`.

GPTQ peaks at ~38 GB of memory with the default calibration size; on a 32 GB Mac, lower `NCAL` in `quant/q9_gptq.sh`
or expect heavy swapping
(a smaller calibration set gives slightly different weights than ours).

## Reproduce

All scripts source `env.sh`. Long steps write `$Q9_WORK/logs/*.busy` while they run. `tools/memguard.sh` wraps a job
and pauses it when free memory runs low.

1. **Quantize the target** (GPTQ). It needs WikiText-2 in `$Q9_WORK/data/wiki`, in the layout anemll-forge's
   GPTQ script reads.
   ```bash
   quant/q9_gptq.sh                     # -> $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128
   $FORGE_PY quant/patch_int8.py $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128 \
       $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128_i8l8_15b 8-15
   ```
2. **Build and compile the ANE target.**
   ```bash
   build/q9_build_v16.sh $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128_i8l8_15b \
       TAPS=1,5,9,13,17,21,25,29 GDN_P=16 VERIFY_ROWS=8,16
   ```
   Pipelined prefill (`PP=1`, the default) also needs the build's effective weights for the GPU. Write them with
   `build/gh_extract.py` (`OUTD=$Q9_MODELS/qwen35-9b-ane/gpu_half`; see its docstring), or serve with `PP=0`.
   `build/gh_pack.py` writes the packed form shipped in the prebuilt release.
3. **Drafters.** These are research scripts, so read each docstring first.
   - Head-subset ranking: `build/vocab_rank.py`. After KD, `build/vocab_rank_kd.py` re-ranks by the ANE target's own
     argmax counts.
   - DFlash: `build/dflash_coreai_build.py`, with `DRAFTER` = the z-lab checkpoint or a distilled one.
     `distill/kd2_pipe.sh` is the KD pipeline:
     1. teacher text (`distill/gen.py`);
     2. ANE-target features (`distill/kd_feats.py`);
     3. training (`distill/kd_train.py`, MLX);
     4. build.
   - MTP head: `build/mtp_accept_study.py` (dump target states) → `build/mtp_offline.py` (LUT4 export) →
     `build/mtp_coreai_build.py`. `build/mtp_env.sh` has its environment.
4. **Serve.**
   ```bash
   runtime/serve_q9.sh 16384            # OpenAI API on 127.0.0.1:8775, model name "q9"
   ```
   `BUILD=`, `DF=` and `HY_MTP=` pick the packages. Every other switch is documented in the script.
   On an M4, build the M4 target instead (it also runs on an M6):
   ```bash
   L0MIX=1 $FORGE_PY quant/patch_lut6.py $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128 \
       $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128_l6l8_15_l0m6 8-15 -
   build/q9_build_m4.sh $Q9_WORK/gptq/export/q9_lut4_gptq_aw_asym_mix128_l6l8_15_l0m6 \
       TAPS=1,5,9,13,17,21,25,29 GDN_P=16 VERIFY_ROWS=8,16
   M4=1 runtime/serve_q9.sh 16384
   ```
   On an M4, compile with `COREAI_ALLOW_PRE_M5=1` (forge patch 0006; `M4=1` sets it for the server).
5. **Measure.**
   - `eval/run_q9_serve_full.sh` runs speed and power at 8K/16K plus IFEval / HumanEval+ / CMMLU.
   - `eval/bounds_bench.py` covers CMMLU-335, Chinese writing, and greedy / sampling / thinking speed.
   - `eval/gpu_df_server.py` is the GPU + DFlash baseline behind the same API.
   - `eval/qsens.py` measures quantization sensitivity on the GPU.
   - `eval/power/` reads per-rail SMC power without sudo.

## Layout

```
env.sh            paths (Q9_MODELS, Q9_WORK, FORGE, FORGE_PY, MLX_PY, ...)
patches/          anemll-forge patches (git am onto 703131e)
quant/            GPTQ recipe, INT8 layer patch, LUT6 layer patch (M4)
build/            ANE target / DFlash / MTP Core AI builds, head-subset ranking, cache repair
runtime/          serve script and the drafters the server imports (MTP_DRAFTER_DIR)
distill/          drafter knowledge distillation from the ANE target
eval/             speed, power, quality, sensitivity, GPU baselines
data/             zh calibration rows (token ids)
tools/            memguard
docs/m4/          M4 results and porting log (Chinese), probe scripts
```

## License

MIT (`LICENSE`). Third-party terms are in `NOTICE.md`.
