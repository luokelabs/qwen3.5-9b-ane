# Qwen3.5-9B ANE 版在 M4 上跑不起来：问题说明（给同事）

2026-12-01 凌晨在 M4 Mac mini 上试的。结论：**发布的包在 M4 的 ANE 上，8 个层包全部编译失败**，Core AI 会悄悄把它们退到 GPU。只有输出头（`head_T8`）和 MTP 草稿模型能在 ANE 上编过。所以 M4 的 ANE 速度还没有测出来。

## 环境

| 项 | 值 |
|---|---|
| 机器 | Mac16,10（M4，24 GB），ANE `h16g`，16 核，`BondedModeSupported=0`（不支持 bonded 编译模式） |
| 系统 | macOS 27.2.1（26B131），Xcode 27.2，Swift 6.4.2 |
| 代码 | qwen3.5-9b-ane `c6a27d4`；anemll-forge `703131e`，打了 `patches/anemll-forge/` 里的三个补丁；coreai-core 1.0.0b3 |
| 权重 | `luokelabs/Qwen3.5-9B-ane-16k-research`（11-30 的发布版） |

## 依次碰到的问题

| # | 问题 | 我做了什么 | 结果 |
|---|---|---|---|
| 1 | anemll-forge 不让 M5 以前的芯片运行（`scripts/ane_compile_mode.py`） | 加了一个实验开关 `COREAI_ALLOW_PRE_M5=1`，放行后用模式 0（补丁：`m4-scripts/forge_allow_pre_m5.patch`） | 能开始编译。`MPSGRAPH_ANE_BONDED_COMPILE_MODE` 设成 0、1、2 都试了，结果一样 |
| 2 | 注意力里有 FP8（`ATT_INT8MM=s8,s8b,sm8,pvf8`）。每个层包里有 60 对 `coreai.quantize → f8E4M3FN → coreai.dequantize` | 用 `strip_fp8.py` 把这些成对的算子删掉，直接用 FP16 值（和你们给 M5 的做法一样） | 还是编不过 |
| 3 | 第 8–15 层的大矩阵是 INT8 按通道量化（`blockwise_shift_scale`，si8）。L08–11、L12–15 两个包都退到了 GPU：编译缓存 9.7 GB，其他包约 0.5 GB | 用 `int8_to_lut8.py` 改成数值完全相同的每行 LUT8 | 还是编不过，原因是下面第 4 条 |
| 4 | **真正的卡点**：连纯 LUT4 的 L04–07（没有 INT8）也编不过。单拿 `v8_8k` 一个函数，去掉 FP8 和 INT8 激活量化后仍然失败。报错只有一句：`Compiler internal error: Error: MLIR MPS to ANEC conversion failed (default/nonbonded phase)` | 用截断计算图的办法逐个算子定位（`trunc.py` + `cone.py`，每次测试前清掉该包的编译缓存） | 见下 |

## 第 4 条的定位结果（L04–07，`v8_8k`）

只看从某个算子往上的那部分计算图，判断它能不能编过：

1. 第一个编不过的是 `%452 = broadcasting_mul(%451, %139)`，也就是 `conv2d(x 1x4096x1x8, LUT4 权重 8192x4096)` 的输出乘以每通道缩放 `1x8192x1x1`。这个 conv 单独测时不报错。
2. 用 `fold_scale.py` 把每通道缩放并进每行 LUT，这个包里有 23 处，删掉了乘法。之后第一个编不过的变成同一个 conv 输出后面的 `reshape → tensor<8192x8>`，也就是 GDN 的 in_proj 输出接 conv1d 那一段：reshape 成 2 维、slice、transpose 成 `[8,8192]`、和 `conv_sel` 的结果 concat。
3. 对照：
   - MTP 包里也有同尺寸的 `8192x4096` LUT4 conv，在 M4 的 ANE 上编译不报错；输出头（`31040x4096`）也不报错。
   - 所以大矩阵 LUT4 卷积本身没问题，问题在**层包里 conv 输出之后接的 DeltaNet 那段形状变换**：2 维的 `[8192,8]` / `[8,8192]`，以及它前面接的每通道缩放乘法。
   - H16 的编译器转不过去，H18 能。
4. 注意：「不报错」只说明 ANE 编译器没失败，不能 100% 证明运行时就在 ANE 上。我们判断有没有退到 GPU，是看编译错误和缓存大小。

## 想请你们帮的

1. **M4（H16）以前有没有人试过？** 有没有已知的 H16 限制清单，比如张量维数、单维大小上限、哪些形状变换不支持？
2. **能不能导出一份 M4 版的包？** 类似 `ATT_INT8MM_M5` 的做法：
   - 不用 FP8（`ATT_INT8MM=s8,s8b`，或者干脆不量化激活）；
   - 第 8–15 层不用 INT8 按通道量化，改成 LUT，或者先全 LUT4 也行；
   - GDN in_proj 后面那段保持 4 维（`1xCx1xT`），不要 reshape 成 2 维 `[C,T]` 再 transpose；
   - 每通道缩放并进 LUT，或者放到 conv 前面。
3. 或者把 **GPTQ 导出** `q9_lut4_gptq_aw_asym_mix128_i8l8_15b` 发给我们，我们在这边用 `build/q9_build_v16.sh` 换参数重建。GPTQ 峰值约 38 GB，这台 24 GB 的机器自己做不了。
4. 导出器里哪些开关会改 GDN 那段的形状写法？比如 `GDN_FAST=0`、`V3_*`、`GDN_P`。我们可以挨个试。
5. ~~`eval/bounds_bench.py` 的中文 40 题缺题目文件~~：`1a3fd62` 已补上 `eval/zh_holdout40.json`，M4 GPU 的中文、采样、思考三项可以补测，还没测。

## 12-01 下午：单层探针和 M4 测试包

### 单层探针（替身权重，只看图能不能编过）

用 `gpu_half` 的 FP16 权重按发布版的写法量化，导出 L16–19 再编译，看编译缓存里 `ANE_region_` / `GPU_region_` 的个数（`regions.sh`）。

| 探针 | 注意力 `ATT_INT8MM` | 结果 |
|---|---|---|
| L16–19 整包，6 个入口，8K+16K | 发布版 `s8,s8b,sm8,pvf8` | ANE 0 / GPU 30，编不过 |
| 同上 | `s8,s8b` | **ANE 6 / GPU 0，全部编过** |
| 同上，大矩阵全 INT8 | `s8,s8b` | ANE 6 / GPU 0 |
| 单个注意力层（L19） | 空（FP16） | 编过 |
| 单个 GDN 层，缩放并进 LUT / GDN 4 维 / qkv 拆三个 conv | `s8,s8b` | 都编过 |

探针里 GDN 用原来的 2 维写法也编过了，所以上面第 4 条的二分结果可能被别的因素干扰了。探针里 FP8 是唯一稳定复现的失败原因。

### M4 测试包 `luokelabs/Qwen3.5-9B-ane-m4-test`（`83a3788`）

按 README 打了 `anemll-forge-m4-gdn-cm.diff`、换了 `pp_prefill.py`，`COREAI_ALLOW_PRE_M5=1 forge.py compile` 跑完：

| 包 | 结果 |
|---|---|
| 8 个层包 | 全部 `MLIR MPS to ANEC conversion failed`，每个 ANE 0 / GPU 30，退到 GPU |
| `head_T8` | ANE 2 / GPU 0 |

单拿 `chunk_L16-19` 的 `v8_8k` 也编不过。二分加沿输入往上追，第一个编不过的算子是：

```
%416 = coreai.reshape(%415) : tensor<1x8192x1x8xf16> -> tensor<8192x8xf16>   # 第 17 层，GDN in_proj_qkv 的 conv 输出
```

后面接的就是旧写法：`transpose → [8,8192]`、和 `conv_rows @ conv_sel` 的结果 concat 成 `[11,8192]`、再 transpose、reshape 回 4 维做 conv。

**原因：这个包导出时 `GDN_CM` 没有生效。**

- 函数输入里的 conv 状态是 2 维 `tensor<19x8192xf16>`，不是 README 说的 `(1, cdim, 1, P+3)`；
- `manifest.json` 里 8 个层包的 `numerics` 都没有 `GDN_CM`（补丁会在开了 `GDN_CM` 时写进去）；
- 构建脚本 `build/q9_build_m4.sh` 第 19 行有 `GDN_CM=1`，但包不是按它导出的，或者导出时没用打了补丁的 forge。

所以速度没测（层包都在 GPU 上），DFlash 也还没试。请重新导出一份带 `GDN_CM=1` 的层包。

### M4 测试包第 2 版（`04bc9cf4`）

`GDN_CM: true`、`QCONV_SCALE: dw`、`ATT_INT8MM: s8,s8b` 都核实了。编译 35 分钟（L08-11、L12-15 各约 10 分钟，其他约 2.5 分钟）：

| 包 | 结果 |
|---|---|
| 8 个层包 | 全部编不过，每个 ANE 0 / GPU 30 |
| `head_T8` | ANE 2 / GPU 0 |

L16-19 `v8_8k` 的二分指到第 17 层 `in_proj_qkv` 后面的 depthwise 缩放 conv，但这个位置是误导：同样的算子在第 16 层能编过。

**真正的原因：MLP 的在线块状 Hadamard 旋转**（`Hadamard` 类，`groups = n // 1024` 的分组 1×1 conv）。用替身权重探针（L16-19，`s8,s8b`）逐项对照：

| 探针 | 旋转 | 结果 |
|---|---|---|
| `GDN_CM` / `QCONV_SCALE=dw` 各种组合（4 组） | 无 | 都编过，ANE 1 / GPU 0 |
| `GDN_CM=1 QCONV_SCALE=dw` | rin + rmid | 编不过 |
| 同上 | 只有 rin，或只有 rmid | 都编不过 |
| 旧写法（2 维 GDN、乘法缩放） | rin + rmid | 编不过 |
| **单层 L16** | 只有 rin | **编不过** |
| 单层 L16，旋转改成按块 batch matmul（`HAD_BMM=1`） | 只有 rin | 编过 |
| **L16-19 全部 6 个入口，8K+16K，`GDN_CM=1 QCONV_SCALE=dw HAD_BMM=1`** | rin + rmid | **ANE 6 / GPU 0，全部编过** |

所以 H16 编不过的是**分组 1×1 conv**（每组 1024 通道），和 GDN 写法、缩放写法、注意力（去掉 FP8 后）无关。改法：把旋转写成按块矩阵乘，数学上完全等价：

```python
w = self.conv.weight.view(G, B, B)                       # G = n // 1024 块，B = 1024
return torch.matmul(w, x.reshape(G, B, T)).reshape(1, n, 1, T)
```

补丁在 `m4-scripts/forge_had_bmm.patch`（环境变量 `HAD_BMM=1`，打在 `anemll-forge-m4-gdn-cm.diff` 之后）。探针用 `PROBE_ROT=1` 加旋转（`m4_probe.py`）。

**请 M6 那边**：用 `HAD_BMM=1`（或直接改成矩阵乘）重新导出 8 个层包，其他开关保持第 2 版。第 8–15 层的 INT8 这次没单独测；如果加了旋转改法后 L08-11 / L12-15 还编不过，再试 `M4_LUT8=1`。

### M4 测试包第 3 版（`871c2ba7`，加了 `HAD_BMM`）：能在 ANE 上跑了

forge 先 checkout 两个文件，再打包里的 `anemll-forge-m4-gdn-cm.diff`。编译前清掉了第 2 版这 9 个包的旧缓存。用 `COREAI_ALLOW_PRE_M5=1 forge.py compile` 编完 9 个包共 45m56s，每个层包 5m35s–6m06s。

**编译结果：8 个层包都在 ANE 上**，第 8–15 层的 INT8 也编过了，不需要 `M4_LUT8=1`。

| 包 | ANE 区段 / GPU 区段 |
|---|---|
| `chunk_L00-03` … `chunk_L28-31`（8 个） | 每个 6 / 0（8K、16K 各 3 个入口） |
| `head_T8` | 2 / 0 |
| DFlash `dflash_lut4_h98304_kdq2t16_vk`（公开仓库） | 3 / 0 |
| MTP `mtp_lut4_h32768_vk`（公开仓库） | 3 / 0 |

两个草稿模型是在起服务时现编的（缓存目录 20:19:30 新建），**H16 上能编过**，里面没有碰到分组 conv 的问题。

**速度**：用 `HF_DIR=<公开仓库> BUILD=<测试包>/target PP=0 runtime/serve_q9.sh 16384` 起服务，测法和上面的 GPU 对照一样。这次测的时候机器空闲，待机 10.9 W。

| 场景 | M4 ANE（第 3 版，DFlash+MTP） | M4 GPU + DFlash | M4 GPU 不带草稿 |
|---|---|---|---|
| 8K 出字 tok/s（每 token 能耗） | **42.5（0.39 J）** | 38.4（约 0.93 J） | 17.2（约 1.9 J） |
| 16K 出字 tok/s（每 token 能耗） | **41.1（0.45 J）** | 35.1（约 1.08 J） | 17.6（约 1.9 J） |
| 冷启动读入 8K / 16K tok/s | **277 / 279** | 225 / 209 | 223 / 208 |
| 短提示：代码 / JSON tok/s | 40.8 / 48.0 | 58.8 / 61.1 | 18.7 / 19.2 |
| 短提示：英文散文 / 中文 tok/s | **10.4 / 10.1** | 25.4 / 20.3 | 19.3 / 19.3 |
| 贪心 40 条（`bounds_bench greedy`） | 11.3 tok/s，1.47 J/token | — | — |

- 8K/16K 填充出字测的是代码题，接受率高，所以 ANE 比 GPU + DFlash 快一点，能耗只有它的 40% 左右。16K 三次里有一次掉到 26.1 tok/s，另外两次是 42.8 和 41.1。
- **散文和中文只有约 10 tok/s，是 GPU 不带草稿的一半**。按每轮验证可以算出 M4 上一轮（草稿加验证）约 190 ms：代码 40.8 tok/s ÷ 7.76 token/轮，中文 10.1 ÷ 1.82。M6 上每轮约 45–50 ms，M4 慢约 4 倍。接受率低的时候，这个每轮开销没有被摊薄。
- 输出内容正常，16K 填充的代码题回答和 GPU 版意思一致。
- 没测：`PP=1`（预填充时第 16–31 层走 GPU），以及不带草稿的 ANE 单 token 出字速度。

原始结果在 `~/q9-work/results/m4_ane_v3_pp0_{speed,power}.json` 和 `q9_bnd_greedy_m4_ane_v3_pp0.json`，编译日志是 `~/q9-work/m4test3_compile.log`。

### 散文和中文为什么慢：不带草稿、少猜草稿两项实测（12-01 晚）

都用第 3 版测试包，`PP=0`，贪心，每次生成 256 个 token，每项 3 次。

| 配置 | 英文散文 tok/s | 中文 tok/s | 代码 tok/s |
|---|---|---|---|
| 原配置（DFlash + MTP，MTP 每轮猜 5 个） | 10.1 | 9.7 | 40.1 |
| 只用 DFlash，每轮验证 8 行（`HY_FORCE=df DF_ROWS=8`） | 10.3 | 8.9 | 32.5 |
| MTP 每轮猜 2 个（`HY_MTP_K=2`） | 10.2 | 9.8 | 40.2 |
| MTP 每轮猜 1 个（`HY_MTP_K=1`） | 8.9 | 8.9 | 40.0 |
| 不带草稿（`--plain`） | 6.1 | 6.1 | 6.1（16K 填充后也是 6.0） |

服务日志里每轮的耗时（散文，上下文约 290）：**每轮约 190 ms，其中验证约 162 ms，草稿约 22 ms**。验证 16 行约 168 ms，和 8 行差不多。

结论：

- **瓶颈是目标模型在 M4 ANE 上调一次就要约 165 ms**（M6 上约 45–50 ms）。不带草稿时出字就是 1 / 0.165 ≈ 6 tok/s。
- 少猜草稿最多省下草稿那约 22 ms，接受的 token 还会变少，所以散文和中文都没变快。调草稿配置解决不了，**要把单次调用变快**。
- 散文和中文每轮只接受约 1.8–1.9 个 token，所以只有约 10 tok/s。代码每轮接受约 7.8 个，所以有约 40 tok/s。

想请 M6 会话看的方向（这台机器可以帮着测）：

1. 按层包测单次调用时间，看是 8 个包都慢，还是某几个（比如第 8–15 层的 INT8，或者按块矩阵乘的 Hadamard）特别慢；
2. 短上下文现在走的也是 8K 入口，加一个 2K/4K 入口能不能让单次调用变快；
3. 对低接受率的文本，M4 上是否改走 GPU（GPU 不带草稿约 19 tok/s）。

原始数据在 `~/q9-work/logs/m4v3_sweep.txt`、`m4v3_{plain_server,df8,mtpk2,mtpk1,base}.log`。

### 逐包单次调用时间（12-02，`tp_time.py`，N=30）

命令：`COREAI_ALLOW_PRE_M5=1 N=30 $FORGE_PY swift_bridge/tp_time.py <包>`，在 `$FORGE/coreai` 下运行。探针包来自测试仓库 `c4ef9122` 的 `probes/`。原始输出在 `~/q9-work/logs/m4v3_tp_time.log`。

**三个 Hadamard 探针（L04-07，只有 8K 入口）：J、K 都能在 H16 上编过**，三个包都是 3 个 ANE 区段、0 个 GPU 区段。

| 探针 | M4 `v8_8k` ms | M4 `v16_8k` ms | M4 `p64_8k` ms | M4 加载后 wired（`v8_8k` 后累计） | M6 `v8_8k` ms |
|---|---|---|---|---|---|
| `H_hbmm`（第 3 版写法） | 12.45 | 13.30 | 18.44 | +0.87 GB | 5.10 |
| `J_hshared` | **10.29** | 11.21 | 16.26 | +0.53 GB | 4.43 |
| `K_hconv` | 10.66 | 11.49 | 16.40 | +0.48 GB | 4.44 |

J 比 H 每包快约 2.2 ms（约 17%），wired 少约 0.35 GB；K 和 J 差不多。`model load` 那一行和 `total wired added` 受上一个进程释放内存的影响，H 的那次是 +7.27 GB / 6.58 GB，不可信，所以表里用的是 `v8_8k` 那一行的累计值。

**第 3 版 `target/` 各包**（`v8_8k`，ms）

| 包 | M4 | M6 | M4 / M6 |
|---|---|---|---|
| L00-03 | 16.55 | 5.6 | 3.0 倍 |
| L04-07、L16-19、L20-23、L24-27、L28-31（LUT4） | 各 12.0–12.1 | 各 5.0 | 2.4 倍 |
| **L08-11、L12-15（INT8）** | **各 37.9–38.0** | 各 7.5 | **5.1 倍** |
| head_T8（`h8`） | 8.00 | 3.6 | 2.2 倍 |
| **合计** | **约 160** | 约 50 | 3.2 倍 |

- 合计约 160 ms，和服务日志里每轮验证约 162 ms 对得上。
- **两个 INT8 包一共约 76 ms，差不多占一半。**在 M4 上，INT8 按通道（`constexpr_blockwise_shift_scale`）这种写法特别慢：是同样 4 层 LUT4 包的 3 倍多，而 M6 上只慢 1.5 倍。INT8 包的 `p64_8k` 也是约 39 ms，几乎和 8 行一样，说明时间花在权重上，不在计算上。
- LUT4 包在 M4 上是 M6 的 2.4 倍，比较接近两边 ANE 的正常差距。
- 16K 入口比 8K 慢约 3–5%，和 M6 一样。

**粗估**：如果 8 个层包都换成 J 写法（每包少约 2 ms），INT8 两包又能降到和 LUT4 包相当（约 10 ms），一次调用约 16.6 − 2 + 7 × 10 + 8 ≈ 93 ms，比现在快约 1.7 倍。这样不带草稿约 11 tok/s，散文和中文约 17 tok/s，仍然低于 GPU 不带草稿的约 19 tok/s。只换 J 写法、不动 INT8 的话，约 145 ms。

建议下一步测：第 8–11 层用 `M4_LUT8=1`（每行 LUT8）和纯 LUT4 各出一个单包，在 M4 上用 `tp_time` 比。M6 上每行 LUT8 慢 2.5 倍，但在 M4 上它对比的是慢 5 倍的 INT8，结果可能不同。

### 第 8–11 层三种量化的单包对比（12-02，`tp_time.py`，N=30）

探针来自测试仓库 `d9516d92` 的 `probes/`，三个都用 `HAD_BMM=shared`（J 写法），只有 8K 入口。**三个都能在 H16 上编过**，各 3 个 ANE 区段、0 个 GPU 区段。原始输出在 `~/q9-work/logs/m4_lmn_tp_time.log`。

| 包 | 第 8–11 层 | 包大小 | M4 `v8_8k` | M4 `v16_8k` | M4 `p64_8k` | M4 wired（`v8_8k` 后累计） | M6 `v8_8k` | M4 / M6 |
|---|---|---|---|---|---|---|---|---|
| `L_i8_shared` | INT8 | 829 MB | **36.14 ms** | 37.28 | 37.44 | +0.93 GB | 6.88 ms | 5.3 倍 |
| `M_lut8_shared` | 每行 LUT8 | 915 MB | **33.42 ms** | 34.94 | 60.11 | +1.02 GB | 17.15 ms | 1.9 倍 |
| `N_lut4_shared` | 纯 LUT4 | 421 MB | **10.26 ms** | 11.19 | 16.30 | +0.53 GB | 4.39 ms | 2.3 倍 |

结论：

- **M4 慢在 8 位权重**：同样 4 层、同样写法，纯 LUT4 是 10.3 ms，和其它 LUT4 包一样；INT8 是 36.1 ms，慢 3.5 倍，而权重只大 2 倍。
- **LUT8 在 M4 上没有反过来**：`v8` 33.4 ms，只比 INT8 快约 8%，没解决问题；预填充 `p64` 还慢到 60 ms。所以在 M4 上，不管是 INT8 还是 LUT8，8 位权重都慢。
- L 比第 3 版 INT8 包（37.9 ms）快约 1.8 ms，就是 J 写法省下的。
- 换算到整个模型（8K，8 行）：
  - 全换 J 写法、第 8–15 层保持 INT8：约 14.6 + 5 × 10.3 + 2 × 36.1 + 8 ≈ 146 ms；
  - 全换 J 写法、第 8–15 层改 LUT4：约 14.6 + 7 × 10.3 + 8 ≈ 95 ms（掉约 5 个 CMMLU 分，不能直接发布）。
- 不可信的数字：每个包的 `total wired added`，以及 M 包 `p64_8k` 那一行的 +8.43 GB，都受上一个进程释放内存和编译进程的影响。表里只用 `v8_8k` 那一行的累计值。

如果要折中，下一步可以在 M4 上测：第 8–11 层只把部分矩阵改回 LUT4，或者用 LUT6，各出一个单包，看耗时是不是按 8 位权重的比例线性下降。

### 第 8–11 层 LUT6 单包（12-02，`tp_time.py`，N=30）

探针 `probes/O_lut6_shared`，来自测试仓库 `3415b578`。第 8–15 层每个矩阵一张 64 项表，加每行缩放，用 `HAD_BMM=shared`，只有 8K 入口。**在 H16 上能编过**，3 个 ANE 区段、0 个 GPU 区段，编译 178 s。原始输出在 `~/q9-work/logs/m4_o_tp_time.log`。

| 包 | 第 8–11 层 | 包大小 | M4 `v8_8k` | M4 `v16_8k` | M4 `p64_8k` | M4 wired（`v8_8k` 后累计） | M6 `v8_8k` | M4 / M6 | CMMLU-335（M6 GPU 模拟） |
|---|---|---|---|---|---|---|---|---|---|
| `N_lut4_shared` | LUT4 | 421 MB | 10.26 ms | 11.19 | 16.30 | +0.53 GB | 4.39 ms | 2.3 倍 | 77.0% |
| **`O_lut6_shared`** | **LUT6** | 625 MB | **12.26 ms** | **12.64** | **17.73** | **+0.73 GB** | 5.74 ms | 2.1 倍 | **80.0%** |
| `L_i8_shared` | INT8 | 829 MB | 36.14 ms | 37.28 | 37.44 | +0.93 GB | 6.88 ms | 5.3 倍 | 81.5% |

结论：

- **LUT6 在 M4 上接近 LUT4**：`v8_8k` 只比 LUT4 慢 2.0 ms（+20%），比 INT8 快 3 倍；预填充 `p64_8k` 也只慢 1.4 ms。M4 / M6 的倍数（2.1）和 LUT4（2.3）同一档，没有 8 位权重那种 5 倍的掉速。
- wired 在 LUT4 和 INT8 之间，大致随包大小走。
- 换算到整个模型（8K，8 行），全换 J 写法、第 8–15 层改 LUT6：约 14.6 + 5 × 10.3 + 2 × 12.3 + 8 ≈ **99 ms**，比 INT8 方案（约 146 ms）少约 1/3，只比 LUT4 方案（约 95 ms）多 4 ms。
- 按第 3 版实测的草稿开销（约 22 ms/轮）粗估，每轮从约 190 ms 降到约 125–130 ms，散文和中文可能从约 10 tok/s 到约 14 tok/s，代码可能到 60 tok/s 左右。这只是按单包时间加出来的估计，要等整包出来实测。
- 不可信的数字：`model load` 那行的 wired +7.41 GB、`total wired added` 6.66 GB，以及 `v16`、`p64` 两行的负数，都受上一个进程释放内存的影响。表里只用 `v8_8k` 那一行的累计值。
- `m4-scripts/regions.sh` 原来只查 `python/` 缓存目录，tp_time 的缓存在 `python3-11/`，已改成两个都查。

### M4 测试包第 4 版（`6497cc4a`：全部 J 写法，第 8–15 层 LUT6）（12-02）

改动：Hadamard 全部换成 `HAD_BMM=shared`，第 8–15 层从 INT8 换成 LUT6（探针 O 的格式，从 bf16 直接取整，没走 GPTQ）。forge 先 checkout 两个文件，再打包里新的 `anemll-forge-m4-gdn-cm.diff`（第 3 版的 diff 和 `cm_test.py` 备份在 `~/q9-work/`）。`runtime/pp_prefill.py` 不变。编译前清掉了第 3 版和第 4 版这 9 个包的缓存。

**编译**：`COREAI_ALLOW_PRE_M5=1 forge.py compile` 共 44m54s，每个层包 5m17s–5m58s。**9 个包都在 ANE 上**：8 个层包各 6 个 ANE 区段、0 个 GPU 区段，`head_T8` 2 / 0。`head_T8` 只用了 3 s，像是没有重新编译，但区段正常。

**逐包单次调用时间**（`tp_time.py`，N=30，ms）。原始输出在 `~/q9-work/logs/m4v4_tp_time.log`。

| 包 | 第 4 版 `v8_8k` | `v8_16k` | `v16_8k` | `p64_8k` | 第 3 版 `v8_8k` |
|---|---|---|---|---|---|
| L00-03 | 14.51 | 15.12 | 15.59 | 21.02 | 16.55 |
| L04-07、L16-19、L20-23、L24-27、L28-31（LUT4） | 10.25–10.46 | 10.82–11.67 | 11.18–12.06 | 16.21–16.86 | 12.0–12.1 |
| **L08-11 / L12-15（LUT6）** | **11.75 / 12.36** | 12.33 / 12.92 | 12.58 / 14.83 | 17.67 / 17.99 | 37.9–38.0（INT8） |
| head_T8（`h8`） | 8.18 | — | — | — | 8.00 |
| **合计** | **98.5** | 104.2 | 109.5 | — | 约 160 |

- 整模型一次调用 **98.5 ms，和按单包估的 99 ms 一致**，比第 3 版快 1.6 倍。
- 每个包 `tp_time` 都要再加载约 150 s：它用的是 `python3-11` 缓存目录，和 `forge.py compile` 的 `python/` 不是同一个，所以又编了一遍。
- 不可信的数字：各包 `model load`、`total wired added` 那两行，以及好几行累计 wired 是负数或 +5 GB 以上，都受上一个进程释放内存的影响，没有放进表里。

**服务实测**（`PP=0`，DFlash + MTP，测法和第 3 版一样；脚本 `~/q9-work/scratch/m4v4_run.sh`）。

| 场景 | 第 4 版 | 第 3 版 | M4 GPU + DFlash | M4 GPU 不带草稿 |
|---|---|---|---|---|
| 8K 出字 tok/s | **69.4** | 42.5 | 38.4 | 17.2 |
| 16K 出字 tok/s | **66.0** | 41.1 | 35.1 | 17.6 |
| 冷启动读入 8K / 16K tok/s | **388 / 379** | 277 / 279 | 225 / 209 | 223 / 208 |
| 短提示：代码 / JSON tok/s | **71.8 / 72.3** | 40.8 / 48.0 | 58.8 / 61.1 | 18.7 / 19.2 |
| 短提示：英文散文 / 中文 tok/s | **16.3 / 14.6** | 10.4 / 10.1 | 25.4 / 20.3 | 19.3 / 19.3 |
| 不带草稿（`--plain`），散文 / 中文 / 代码 | **10.1 / 10.1 / 10.1** | 6.1 / 6.1 / 6.1 | — | 约 19 |
| 贪心 40 条（`bounds_bench greedy`）tok/s | 17.7 | 11.3 | — | — |

每轮耗时（服务端 `phase_seconds` ÷ 轮数，ms）：

| 题 | 第 4 版：每轮 / 验证 / 草稿 | 第 3 版：每轮 / 验证 / 草稿 |
|---|---|---|
| 散文 | 132 / 106 / 21 | 191 / 162 / 23 |
| 中文 | 120 / 99 / 17 | 191 / 162 / 23 |
| 代码 | 142 / 113 / 23 | 197 / 168 / 24 |

结论：

- **单次调用从约 160 ms 降到约 100–110 ms**，各项出字都快了约 1.5–1.7 倍。8K/16K 出字和代码、JSON 都超过 M4 GPU + DFlash，读入快约 1.7 倍。
- **散文和中文仍然比 GPU 慢**：16.3 / 14.6 tok/s，GPU + DFlash 是 25.4 / 20.3，GPU 不带草稿是 19.3。这两种题每轮只接受约 2 个 token，每轮约 120–130 ms 摊不薄。
- 不带草稿是 10.1 tok/s，正好是 1 / 0.099 s。
- 输出正常：代码、JSON 的前 110 个字符和第 3 版相同；散文、中文从第一两句开始换了措辞，意思正常（第 8–15 层量化变了，这在意料之中）。
- **能耗不可信，没有填**：测的时候有 ffmpeg、Slack、Chrome 在跑，待机 24.8 W（第 3 版测时 10.9 W），出字时的读数（19–39 W）比待机还低。要等机器空闲重测。
- 没测：`PP=1`。

**M6 的验证结果**（12-02，M6 转来）：8 条冒烟测试都正常，包括 5.9K 长上下文的摘要。CMMLU-335 在 ANE 上实测 268/335 = **80.0%**，和 GPU 模拟一致（INT8 版 81.5%，纯 LUT4 77.0%）。M6 认为，掉 1.5 个点、换来 M4 上单次调用从 160 ms 降到 98.5 ms，值得。

**L00-03 为什么慢**（M6 的判断）：第 0 层的 linear-attn mixer（`in_proj_qkv` / `in_proj_z` / `out_proj`）还是 bf16，没有量化。M6 在 GPU 上模拟把这三个矩阵改成 LUT6：cos 约 0.9992，CMMLU 270/335（80.6%），不掉分。要做的话，第 5 版就是第 4 版加上第 0 层 mixer LUT6，到时在 M4 上测 L00-03 的耗时。head 的 8.2 ms 暂时不动。

原始结果在 `~/q9-work/results/m4_ane_v4_pp0_{speed,power}.json`、`q9_bnd_greedy_m4_ane_v4_pp0.json`，汇总是 `~/q9-work/logs/m4v4_run.txt`，编译日志是 `~/q9-work/m4test4_compile.log`。

## 附：脚本（都在 `notes/m4-scripts/`）

环境变量：`FORGE_DIR`（anemll-forge 目录，默认 `~/forge-9b`）；`Q9_SCRATCH`（`bisect.sh`、`cone.py`、`fresh_load.sh` 要求 `ane_load.py` 和截断出的包放在这里，默认 `~/q9-work/scratch`）。

| 文件 | 用途 |
|---|---|
| `forge_allow_pre_m5.patch` | anemll-forge：加 `COREAI_ALLOW_PRE_M5=1` |
| `strip_fp8.py` / `strip_q8.py` | 删掉 FP8（或 FP8 加 INT8 激活）的量化、反量化成对算子 |
| `int8_to_lut8.py` | 大 INT8 按通道权重改成等价的每行 LUT8 |
| `fold_scale.py` | 把 LUT conv 之后的每通道缩放并进每行 LUT |
| `trunc.py` / `bisect.sh` / `cone.py` | 截断计算图，二分、沿输入往上追，找第一个编不过的算子 |
| `ane_load.py` / `fresh_load.sh` | 用 `compute="ane"` 加载一个包，`fresh_load.sh` 会先清掉它的编译缓存 |
| `ophist.py` | 按函数统计算子数量 |

## M4 GPU 对照实测（12-01 00:11–00:52）

脚本和 M6 那次一样：`speed_bench_any.py`、`m6_compare_bench.py`，贪心解码，关思考，每次生成 256 个 token。GPU 模型用的是 luoke-core 的 `Qwen3.5-9B-4bit`。

**注意**：测的时候 Spotlight 在建索引，整机负载约 10，所以数字可能偏低。每 token 能耗是用 mactop 测的整机功率（含待机）除以出字速度。

| 场景 | M4 GPU + DFlash | M4 GPU 不带草稿 | M6 GPU + DFlash | M6 GPU 不带草稿 |
|---|---|---|---|---|
| 8K 出字 tok/s（每 token 能耗） | 38.4（约 0.93 J） | 17.2（约 1.9 J） | 66.6（0.636 J） | 29.5（0.794 J） |
| 16K 出字 tok/s（每 token 能耗） | 35.1（约 1.08 J） | 17.6（约 1.9 J） | 56.3（0.692 J） | 27.9（0.857 J） |
| 冷启动读入 8K / 16K tok/s | 225 / 209 | 223 / 208 | 1130 / 1050 | 1027 / 996 |
| 短提示：代码 / JSON tok/s | 58.8 / 61.1 | 18.7 / 19.2 | 95.5 / 103 | 约 32 |
| 短提示：英文散文 / 中文 tok/s | 25.4 / 20.3 | 19.3 / 19.3 | 46.3 / 36.1 | 约 32 |

原始结果在 `~/q9-work/results/m4_gpu_{plain,dflash}_{speed,power}.json`。
