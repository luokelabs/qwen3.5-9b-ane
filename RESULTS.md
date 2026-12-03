# Results

M6 Mac mini, 32 GB, macOS 27.0.1. Measured 2026-11-30. Code comments cite "results 3.xx", which are sections of our lab
notebook; the numbers that matter are collected here.

## Configurations

| name | what |
|---|---|
| **ANE** | this repo's default: `runtime/serve_q9.sh`. The target is LUT4 GPTQ with INT8 layers 8–15; KD DFlash and MTP head, hybrid drafting. |
| ANE LUT4 | the same, but the target is LUT4 in every layer (the previous default) |
| GPU + DFlash | MLX 4-bit Qwen3.5-9B with z-lab's MLX DFlash loop: block 5, 4-bit drafter, greedy only (`eval/gpu_df_server.py`) |
| GPU | the same MLX 4-bit model without a drafter (mlx-lm) |

The GPU 4-bit model scores the same as bf16 on CMMLU-335 (81.5%, 16 / 16 one-side-only answers), so it is a fair
quality reference.

All speed runs go through the same OpenAI-style API and the same client (anemll-forge `m6_compare_bench.py`,
`eval/speed_bench_any.py`, `eval/bounds_bench.py`). Settings: greedy, thinking off, 256 new tokens. Power is
whole-machine mactop at 1 s. "Net" subtracts idle.

## Speed and energy

| | ANE LUT4 | **ANE** | GPU + DFlash | GPU | **ANE vs GPU + DFlash** |
|---|---|---|---|---|---|
| Chinese, 40 prompts: tok/s | 45.3 | **40.7** | 38.3 | 30.8 | 1.06× |
| Chinese: J/token (net) | 0.434 (0.381) | **0.468 (0.420)** | 1.100 (1.043) | 0.775 | −57% |
| code / prose / JSON / Chinese, short prompts: tok/s | 139 / 41.5 / 166 / 39.8 | **135 / 37.3 / 160 / 36.4** | 95.5 / 46.3 / 103 / 36.1 | ~32 | 1.41× / 0.81× / 1.55× / 1.01× |
| decode after 8K prompt: tok/s, J/token | 146.6, 0.136 | **142.8–147.7, 0.136–0.146** | 64.8–76.3, 0.551–0.647 | 29.5, 0.794 | 1.9–2.3× (median 2.2×), −75 to −79% |
| decode after 16K prompt | 139.3, 0.141 | **136.7–141.3, 0.149–0.156** | 56.3–65.9, 0.609–0.727 | 27.9, 0.857 | 2.1–2.5×, −72 to −80% |
| prefill 8K: tok/s, J/token | 1214, 0.021 | **1157, 0.026** | 1130, 0.0285 | 1027, 0.035 | 1.02×, −9% |
| prefill 16K | 1211, 0.032 | **1127, 0.036** | 1050, 0.039 | 996, 0.040 | 1.07×, −8% |

- Long-context rows give the range over 4 runs of each side (the GPU 16K value of 65.9 is from an earlier day; today's three runs gave 56.3–57.1). The bench inserts a random nonce into every prompt, so the generated text, and with it the draft acceptance, changes from run to run. We quote **about 2.2× at 8K–16K** rather than the single best ratio.

- Speculative decoding depends on the text. The ANE wins on structured output and long context. It is level on
  Chinese chat and 20% slower on English prose, where the GPU's short-block DFlash accepts more.
- INT8 in layers 8–15 costs the ANE 10% on Chinese / prose, 2–7% on code / JSON / long context, and 5% in prefill.

### Sampling and thinking mode

GPU + DFlash runs greedy only, so these compare against the GPU without a drafter. Chinese hold-out prompts.

| mode | ANE tok/s | ANE J/token (net) | GPU tok/s | GPU J/token (net) | ANE vs GPU |
|---|---|---|---|---|---|
| sample: temp 0.7, top_p 0.8, top_k 20, presence 1.5 (40 × 256) | 36.4 | 0.507 (0.440) | 30.2 | 0.786 (0.721) | +21%, −35% |
| thinking on: temp 1.0, top_p 0.95, top_k 20 (20 × 1024) | 49.0 | 0.387 (0.338) | 30.0 | 0.791 (0.703) | +63%, −51% |

Rejection-sampled verification keeps the target's sampling distribution. Thinking text drafts well.

### Where the power goes (SMC rails, no sudo; `eval/power/`)

mactop reads 0 W for CPU / ANE on M6. The SMC exposes float `P***` keys to an ordinary user. We mapped them with
single-unit loads:
- `PP1b` is the GPU.
- `PP0b` is the CPU cluster. It also rises ~5 W in ANE decode.
- `PP2b` / `PP4b` / `PP9b` / `PZD1` move with memory traffic.

No rail moves with the ANE alone. In decode the machine draws 19.6 W on the ANE vs 23.9 W on the GPU (`PSTR`, LUT4
build).

## Quality

| | ANE LUT4 | **ANE** | reference |
|---|---|---|---|
| CMMLU, 335 q (5 per subject, seed 1), measured on the ANE | 76.4% | **81.5%** | GPU 4-bit 81.5%, bf16 81.5% |
| MMLU, 285 q (5 per subject, seed 1), GPU simulation of the ANE weights | 75.1% | **76.1%** | bf16 76.5% |
| Chinese long-form writing, 30 prompts, blind pairwise vs GPU 4-bit | 10 : 20 | **12 : 16, 2 ties (p 0.57)** | |
| IFEval / HumanEval / HumanEval+ (160 q) | 82.8 / 81.3 / 75.0 | 84.4 / 81.3 / 71.9 | paired differences 2/4 and 3/2: noise |

- **Why INT8 in layers 8–15.** `eval/qsens.py` loads an MLX copy of the ANE's effective weights on the GPU, puts tensor
  groups back to bf16 and reruns CMMLU-335. The LUT4 loss (77.0% vs 81.5%) went away only when layers 8–15 were
  restored (81.5%), and those layers needed both their MLP and their mixer. INT8 per-channel there, simulated first and
  then built, recovers all of it. LUT4's English loss was small (1.4 points, not significant). The loss was mostly
  Chinese knowledge.
- The MMLU rows are GPU simulations with `lm_head` left LUT4, which CMMLU showed does not matter. CMMLU for the ANE is
  measured on the ANE build itself.
- Greedy speculative output equals the target's greedy output, so the drafters do not affect quality.

## Limits

- One machine and one OS build, with 256-token decodes. The prompts are listed in the scripts.
- GPU + DFlash is z-lab's research MLX loop, not a product engine, and has no sampling mode.
- "J/token" is whole-machine energy. ANE-only watts cannot be separated on M6 without root.
- Builds take 4.8 GB (the target) + 0.8 GB (DFlash) + 0.2 GB (MTP). Pipelined prefill adds a 13 GB (on disk) GPU weight copy
  (`PP=0` avoids it).

## M4 Mac mini

M4 Mac mini (Mac16,10, 24 GB, ANE H16), macOS 27.2.1. Measured 2026-12-02/03 on an idle machine (6.0–6.7 W idle),
same clients and settings as above. Full tables, per-rail power and the porting log are in `docs/m4/` (Chinese).

The M4 ANE compiler rejects parts of the M6 graph, and 8-bit weights run about 3.5× slower than LUT4 there, so the M4
target (`build/q9_build_m4.sh`, `target_m4/` in the release) differs from the M6 one:

- **Graph.** DeltaNet conv state channel-major (`GDN_CM`), per-channel scales as depthwise convs (`QCONV_SCALE=dw`),
  the block Hadamard as signs plus one shared 1024×1024 matmul (`HAD_BMM=shared`), INT8 instead of FP8 score pairs.
- **Weights.** Layers 8–15 LUT6 instead of INT8, and the layer-0 DeltaNet mixer (bf16 in the M6 target) LUT6 as well
  (`quant/patch_lut6.py`, `L0MIX=1`); the rest is the same GPTQ LUT4. Size 4.2 GB.
- **Serving.** `M4=1 runtime/serve_q9.sh`: same drafters, `PP=0` by default.

| | **ANE (M4 target, `PP=0`)** | GPU + DFlash | GPU | **ANE vs GPU + DFlash** | M6 ANE |
|---|---|---|---|---|---|
| Chinese, 40 prompts: tok/s | **18.8** | 23.3 | 21.3 | 0.81× | 40.7 |
| Chinese: J/token (net) | **0.761 (0.404)** | 1.415 (1.145) | 1.342 (1.068) | net −65% | 0.468 (0.420) |
| code / prose / JSON / Chinese, short prompts: tok/s | **72.9 / 17.6 / 78.8 / 18.3** | 62.4 / 27.1 / 64.0 / 21.5 | 21.4–21.7 | 1.17× / 0.65× / 1.23× / 0.85× | 135 / 37.3 / 160 / 36.4 |
| decode after 8K prompt: tok/s, J/token (net) | **68.2, 0.211 (0.119)** | 44.2, 0.754 (0.604) | 20.1, 1.520 (1.203) | 1.54×, −72% | 142.8–147.7 |
| decode after 16K prompt | **67.0, 0.213 (0.119)** | 32.5, 1.096 (0.891) | 19.2, 1.600 (1.268) | 2.06×, −81% | 136.7–141.3 |
| prefill 8K: tok/s, J/token (net) | **419, 0.036 (0.021)** | 223, 0.166 (0.136) | 223, 0.162 (0.133) | 1.88×, −78% | 1157 |
| prefill 16K | **416, 0.039 (0.024)** | 209, 0.163 (0.131) | 209, 0.162 (0.132) | 1.99×, −76% | 1127 |
| sampling, Chinese (vs GPU without drafter) | 17.4 tok/s | | 18.5 | 0.94×, net −56% | |
| thinking mode (vs GPU without drafter) | **22.8 tok/s** | | 18.4 | 1.24×, net −64% | |

- **The M4 ANE wins on long context and structured output** (1.5–2.1× decode, ~1.9× prefill, 1.2× code / JSON) at
  one quarter to one fifth of the energy per token.
- **It is slower than the GPU on Chinese chat and English prose.** These accept about 2 tokens per verify cycle, and
  one target call takes ~93 ms on the M4 (about 2× the M6), so drafting cannot hide it. Without drafting the ANE
  gives 10.6 tok/s.
- **`PP=1` does not pay on an M4**: the M4 GPU prefills at only ~220 tok/s, so pipelined prefill is 7–11% slower than
  `PP=0` at 2.8× the energy. It stays the default on M6 only.
- **Quality.** CMMLU-335 of the M4 target, measured on the ANE (on the M6, which runs the same package):
  **80.3%** (269), against 81.5% for the M6 target and 77.0% for LUT4 in every layer. The LUT6 layers are RTN with a
  Lloyd-Max table, not GPTQ. Smoke prompts (code, prose, Chinese, a 5.9K-token summary) all give normal output;
  greedy speculative output equals the target's own greedy output.
- The released `target_m4/` LUT6 tables came from an earlier revision of `patch_lut6.py`'s table fit; the current
  script reproduces them to within 1% (0.4–0.8% of the layer 8–15 indices differ; the layer-0 mixer and every scale are
  bit-identical).
- Limits: one M4, one OS build, 256-token decodes; wired memory was not measured on the M4.
