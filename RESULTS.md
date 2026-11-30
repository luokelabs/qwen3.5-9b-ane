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
