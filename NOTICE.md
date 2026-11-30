# Third-party notices

This repository contains original scripts (MIT, see `LICENSE`) and builds on the following work. No model weights are
distributed here.

| Component | Use here | License |
|---|---|---|
| [Anemll/anemll-forge](https://github.com/Anemll/anemll-forge) | ANE conversion, GPTQ, Core AI build and server. `patches/anemll-forge/` are changes to it (base commit `703131e`), and several scripts here import its modules. | MIT, © the anemll-forge authors |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | target model (downloaded by the user) | Apache-2.0 |
| [z-lab/Qwen3.5-9B-DFlash](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) and the DFlash code | speculative drafter (ANE build, GPU baseline) | see the model card / repository |
| `data/zh_cal_rows.npy` | 256 × 1024 Qwen3.5 token ids of Chinese Wikipedia text, used as GPTQ calibration rows | text: CC BY-SA 4.0, Wikipedia contributors |
| WikiText-2, CMMLU, MMLU (cais/mmlu), IFEval, HumanEval+ (EvalPlus) | calibration and evaluation data (downloaded by the user) | their respective licenses |

The patch files keep anemll-forge's MIT terms. "Ornith" recipe references in comments refer to the published
Ornith-1.5-9B ANE build whose quantization recipe the target follows.
