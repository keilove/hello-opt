# CUDA 高性能算子学习计划

[学习目录](README.md)　/　**30 个任务日**　·　2026-11-05 制定　·　2026-12-15 整理

> **当前阶段　02 / 04　矩阵乘法与 Tensor Core**
>
> 已完成 SGEMM 七版对照和 [WMMA V1、V2 验证](2026-12-15-CUDA学习笔记.md#正确性记录)。下次学习多 warp 输出分工。忘记细节时可从[十组复写练习](README.md#复写练习)重新推导。

[当前进度](#当前进度)　·　[四阶段安排](#四阶段安排)　·　[验收标准](#正确性与性能标准)　·　[月末交付](#月末交付)　·　[记录索引](#学习记录)

---

## 当前进度

| 阶段 | 任务日 | 进度 | 下一项成果 |
|---|---:|---|---|
| [01　访存与归约](#第一阶段--访存归约与-norm) | 1–7 | FP32 基础版已实现 | 补齐 Norm 的类型模板、绑定和性能验证 |
| [02　矩阵乘法](#第二阶段--sgemmtensor-core-与-cutlass) | 8–14 | **WMMA V2 已验证** | 大矩阵 GEMM、边界测试、CUTLASS 与 cuBLAS 对照 |
| [03　分页注意力](#第三阶段--浮点-paged-attention-与-int8-kv-cache) | 15–21 | 待开展 | 浮点 reference 与 INT8 KV cache |
| [04　集成与报告](#第四阶段--vllm-接入与性能报告) | 22–30 | 待开展 | vLLM 注册、测试与性能报告 |

### 实现与验证记录

| 练习 | 已有证据 | 待补内容 |
|---|---|---|
| [CUDA 与 add](2026-10-13-CUDA学习笔记.md) | 启动、索引、同步、Event 计时和带宽实测 | 统一多轮计时 |
| [归约](2026-11-02-CUDA学习笔记.md#归约计时) | warp shuffle、block 归约与原子更新，三组清零＋求和计时 | 未单独测量纯归约时间 |
| [单行 softmax](2026-11-02-CUDA学习笔记.md#正确性结果) | CPU 5/5、GPU 13/13 通过 | 性能基线 |
| [多行 softmax](2026-11-05-CUDA学习笔记.md#多行布局与验证) | 已实现并通过编译检查 | 缺多行运行日志 |
| [RMSNorm](2026-11-05-CUDA学习笔记.md#rmsnorm) | FP32 CPU/GPU 已实现，学习者反馈正常 | 缺完整 GPU 测试日志 |
| [LayerNorm](2026-11-05-CUDA学习笔记.md#layernorm) | CPU 测试反馈通过，FP32 GPU 版已编译 | 缺 GPU 运行日志 |
| [寄存器预取](2026-12-03-CUDA学习笔记.md#正确性与性能) | 六版各通过 19 组，较 padding 耗时减少 0.62%～3.21% | 解释不同尺寸的收益 |
| [双缓冲](2026-12-07-CUDA学习笔记.md#正确性与性能) | 七版各通过 25 组，较预取耗时增加 2.07%～6.12% | 性能计数器受限，尚未定位主因 |
| [WMMA V1](2026-12-15-CUDA学习笔记.md#v1-单次乘加) | 16×16×16，FP16 输入与 FP32 累加，3/3 通过 | 仅覆盖完整子块 |
| [WMMA V2](2026-12-15-CUDA学习笔记.md#v2-沿-k-累加) | M=N=16，K=16、32、64、128、1024，5/5 通过 | V3 扩展行列，后续处理尾部 |

### 向量加法验证

后续 [`add_float4.cu`](../../elementwise/add_float4.cu) 实验补充了 [10 月 13 日的向量化练习](2026-10-13-CUDA学习笔记.md#下次练习)。`block_size = 256`，小尺寸均为一个 block。重点检查不足四个元素、恰好四个和带尾部的输入。

| N | 平均耗时 · μs | 逻辑有效带宽 · GB/s | 结果 |
|---:|---:|---:|---|
| 1 | 5.888 | 0.00 | PASS |
| 3 | 9.283 | 0.01 | PASS |
| 4 | 6.292 | 0.01 | PASS |
| 7 | 6.124 | 0.02 | PASS |
| 8 | 6.516 | 0.02 | PASS |
| 9 | 5.468 | 0.03 | PASS |
| 16,777,216 | 847.258 | 316.83 | PASS |

大输入启动 16,384 个 block，和较早的 naive 记录 316.76 GB/s 接近。两次运行的差距很小，尚不足以证明向量化带来稳定加速。小输入的 0.00 是保留两位小数后的显示值。

## 目标与学习方式

目标是掌握完整开发闭环：写 reference 和测试、实现正确版本、绑定 Python、测量性能、分析瓶颈、优化并形成报告。

- 原定节奏：每天 3–4 小时、每周 6 天，约一个月集中学习，最后两天复盘和补齐。
- 当前按实际掌握情况推进，下面的“第几天”表示学习任务顺序，不是已完成的自然日期。
- 代码原则上由学习者自己逐步实现；助手解释、指导、检查。只有明确要求实现时，助手才修改指定文件。
- 每个算子遵循：**reference → 测试用例 → 正确 kernel → benchmark → profiling → 优化**。
- 主体先完成 FP32 基础版本，后续补 FP16/BF16、不同 shape 与工程集成。

### 实验环境

| 环境 | 学习内容 |
|---|---|
| 本机 WSL＋RTX 3060 Laptop | CUDA 基础、Norm、SGEMM、Tensor Core 入门 |
| AutoDL Linux＋RTX 4090 | Paged Attention、INT8 KV cache、vLLM 集成、最终性能对照 |

实际执行时记录 GPU、驱动、CUDA Toolkit、编译器、PyTorch 和依赖版本。attention 阶段固定 vLLM commit，避免实验中途随主分支变化。

## 四阶段安排

### 第一阶段 · 访存、归约与 Norm

项目示例　[CUDA 基础](../../example/) · [逐元素计算](../../elementwise/) · [归约](../../reduce/)

| 任务日 | 学习与实践 | 验收成果 |
|---|---|---|
| 1–2 | 跑通 hello/add；线程映射、合并访存、错误检查、Event 计时、向量化尾部 | add 正确性测试和带宽基线 |
| 3 | 阅读 sum/max 的逐版优化；shared memory、warp shuffle、同步和原子操作 | 能独立解释并写出 warp/block reduction |
| 4–5 | RMSNorm，再 LayerNorm；先正确版本，再优化归约与输出 | 两个算子的 reference、正确 GPU 版本与优化版本 |
| 6–7 | PyTorch C++/CUDA extension、pybind、dtype 模板、profiling | Python 可 import、三种 dtype 测试、性能报告 |

Norm 是归约与逐元素融合算子，不是单纯的 elementwise。

Python 接口目标：

```python
rms_norm(x, weight, eps) -> y
layer_norm(x, weight, bias, eps) -> y
```

支持连续二维 `[rows, hidden]` CUDA tensor，沿最后一维归约，输入/输出支持 FP32、FP16、BF16，统计量用 FP32。Host 检查形状、dtype、device，并在 PyTorch 当前 CUDA stream 启动 kernel。

LayerNorm 方差使用稳定计算，先学习中心化两遍法，重点测试“大均值、小方差”。后续可以再研究 Welford，不用不稳定的 `E[x²]−E[x]²` 作为默认实现。

**验收**　能解释一行一个 warp、一行一个 block 的取舍，以及 hidden size、向量化、寄存器压力如何影响性能。开发者模式与性能记录贯穿后续阶段，不留到最后才开始。

### 第二阶段 · SGEMM、Tensor Core 与 CUTLASS

项目示例　[SGEMM 系列](../../sgemm/) · [cuBLAS 示例](../../example/cublas_example/) · [个人练习](../../../hello-kernel/sgemm_op/sgemm_op.cu)

按项目 kernel1–7 理解优化思路。个人练习中的七个版本另行命名，并加入了矩形和尾部测试。

| 任务日 | 学习与实践 | 验收成果 |
|---|---|---|
| 8–9 | CPU reference、naive GPU；跑各版本与 cuBLAS；block/thread tiling 和复用 | 正确性检查、线程映射图、版本性能曲线 |
| 10 | shared memory、bank conflict、向量化、预取、双缓冲；复写一个 tiled 版本 | 独立实现 tiled GEMM |
| 11–12 | WMMA，FP16 输入、FP32 累加；非 tile 整数倍的边界处理 | Tensor Core GEMM、精度和尾部测试 |
| 13 | 跑通 CUTLASS C++ TensorOp GEMM，改变 tile；理解 mainloop/epilogue | 固定兼容版本的可运行示例 |
| 14 | 对比自写 CUDA、WMMA、CUTLASS 与 cuBLAS，分析瓶颈 | GEMM 实验报告 |

已完成的 GEMM 起步练习：

```cpp
void matmul_cpu(const float* A, const float* B, float* C,
                int M, int N, int K);
```

A 为 `[M,K]`，B 为 `[K,N]`，C 为 `[M,N]`。先理解行优先索引：`A[i*K+k]`、`B[k*N+j]`、`C[i*N+j]`。CPU reference 通过后，一个 GPU 线程计算一个 C 元素，再学习二维线程映射。

当前沿用 x 对应行 i、y 对应列 j 的约定。已有[七版 FP32 实测](2026-12-07-CUDA学习笔记.md#七个版本的同轮对照)。混合精度 WMMA 已完成单 warp 沿 K 累加，合并访存映射对照另行安排。

学习核心数据流：**global memory → shared memory → register → MMA**。CUTLASS 先跑通一个 C++ 示例，再深入 CuTe；固定与工具链兼容的版本。

**验收**　能解释 Tensor Core 为什么需要足够的数据供给、为什么 occupancy 越高不一定越快。普通 CUDA GEMM 与 Tensor Core GEMM 的对比必须注明 dtype 和累加精度。

参考：[CUTLASS 官方入门](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/quickstart.md)。

### 第三阶段 · 浮点 Paged Attention 与 INT8 KV cache

项目示例　[softmax](../../reduce/softmax/) · [GEMV](../../gemv/)

在 AutoDL Linux＋RTX 4090 开始实验。

| 任务日 | 学习与实践 | 验收成果 |
|---|---|---|
| 15–16 | PyTorch dense attention reference；分页 KV、block table、变长序列 | 独立于 CUDA kernel 的测试基准 |
| 17 | 固定 vLLM commit；定位测试、kernel、算子注册和构建路径 | Python 调用到 CUDA 的流程笔记 |
| 18–19 | FP16/BF16 decode PA，稳定 softmax 与 GQA | 浮点正确版本 |
| 20–21 | INT8 cache 读取、融合反量化；先保证精度 | INT8 PA 正确版本与误差报告 |

首版范围：

- 单 GPU、decode，每序列一个 query token；支持 MHA/GQA。
- head dimension 为 64/128，page size 为 16/32。
- Q/输出 FP16 或 BF16，K/V cache INT8，计算与归约 FP32。
- K/V 分别采用每 token、每 KV head 一个 FP32 scale 的对称量化。
- `scale=max(abs(x))/127`；全零向量 scale=1；四舍五入并裁剪到 `[-127,127]`。
- kernel 内完成分页读取、反量化、QK、稳定 softmax 和 PV，不生成完整反量化 cache。
- cache 量化写入独立准备；“单算子”指消费已有 INT8 cache 的 attention 算子。
- 先一 block 对应一序列的一 query head；长序列资源限制明确后，再考虑分区与合并。

先做“INT8 存储＋浮点 attention”，不同时增加 INT8 Tensor Core attention 的实现负担。vLLM 测试路径随版本变化，以固定 commit 定位实际文件，不盲目照搬历史路径。

**验收**　理解分页索引和 GQA 映射，区分实现误差与量化误差。

参考：[vLLM KV cache 文档](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)。

### 第四阶段 · vLLM 接入与性能报告

| 任务日 | 学习与实践 | 验收成果 |
|---|---|---|
| 22–23 | 按固定 vLLM 版本构建、注册实验算子，测试中直接调用 | vLLM 内可编译、可调用、测试通过 |
| 24–25 | 分析访存、scale、向量化、warp 分工和寄存器压力；逐项优化 | 至少两轮有证据的优化实验 |
| 26–27 | 同一台 4090 对比 BF16/FP16、INT8、可运行的 FP8 baseline | 延迟、误差、cache 大小对照 |
| 28 | 分析最佳/最差 case，整理复现命令 | 最终报告与演示 |
| 29–30 | 补失败用例、整理代码、复写核心流程 | 可重复运行的学习成果 |

接入目标是构建、算子注册和 kernel 测试，不包含完整 serving backend、调度器与 cache 生命周期集成。FP8 baseline 在第三阶段先检查硬件和 backend 可用性；不可运行时保留 BF16/FP16 对照，并记录原因，不编造结果。

## 正确性与性能标准

### 正确性

固定随机种子，报告最大绝对误差、RMSE、归一化 L2 误差；reference 尽量独立于 GPU 实现。

| 算子 | 必测场景 |
|---|---|
| add/reduction | 小尺寸、非向量宽度整数倍、尾部、零值、正负混合 |
| Norm | rows=1/32/256；hidden=127/128/768/1024/4096；常量、大均值小方差 |
| GEMM | 方阵、矩形、非 tile 对齐、不同 K、不同 dtype |
| PA | batch=1/8/32；长度=1/15/16/17/127/1024/4096；混合长度、打乱物理页、MHA/GQA、零 KV |

### 初始误差门槛

| 输出类型 | 绝对容差 atol | 相对容差 rtol |
|---|---:|---:|
| FP32 | 1e-4 | 1e-4 |
| FP16 | 1e-2 | 1e-2 |
| BF16 | 2e-2 | 2e-2 |

按算子分析误差来源后锁定标准。可以采用更严格的门槛，不为通过测试随意放宽。

INT8 PA 两层比较：

1. 对比同一 INT8 cache 反量化后的 PyTorch reference，判断 kernel 实现是否正确。
2. 对比原始浮点 KV reference，判断量化误差；固定测试分布下初始目标为归一化 L2 不超过 2%。

代表性边界 case 使用 Compute Sanitizer。注意初始化要求、atomic 累加前清零、block 同步所有线程一致参与、完整 warp mask 的适用条件。

### 性能口径

- 提前分配数据，预热至少 50 次，计时至少 200 次，独立重复 5 轮，报告中位数和波动。
- 同 GPU、输入、dtype、布局和执行模式比较；跨天结果仅作参考。
- kernel GPU 时间、Python 调用时间、H2D/D2H、量化写入成本分开说明。
- sum 若把清零放在计时区间内，必须标为“清零＋归约”，不能称纯 kernel 时间。
- GEMM 报告 `2MNK/time`；访存算子报告逻辑有效带宽；PA 计入 scale 元数据。
- 逻辑有效带宽不等于 DRAM 带宽，缓存命中可能使前者超过显存理论峰值。
- 不将 profiler 采集时受扰动的运行时间直接当作常规 benchmark 延迟。

Nsight Systems 用于 CPU/GPU 时间线、launch 和同步开销；Nsight Compute 用于 kernel DRAM、计算吞吐、寄存器、stall、Roofline 分析。

“80%”是代表性 case 的挑战目标，而非所有 shape 的硬性门槛：

- 大规模访存算子：争取接近同机实测可持续带宽的 80%。
- 大规模 GEMM：记录相对 cuBLAS/CUTLASS 的性能，冲击 80%。
- PA：精度合格、延迟改善、能解释瓶颈；不要求算力与带宽同时达 80%。

参考：[Nsight Compute 官方文档](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html)。

## 月末交付

| 作品 | 应保留的内容 |
|---|---|
| Norm | RMSNorm、LayerNorm、Python 绑定、三种 dtype、测试和报告 |
| GEMM | tiled CUDA、WMMA、CUTLASS 示例和 cuBLAS 对照 |
| INT8 PA | reference、量化工具、正确版与优化版、vLLM 测试接入 |
| 实验记录 | 环境版本、复现命令、数据表、profiling 截图和优化结论 |

每轮优化都记录**瓶颈假设、修改内容、实测结果、原因分析**。测量不足时写清仍待验证的部分。

首轮范围暂不包含反向传播、任意 stride、prefill、多 GPU、模型级质量评估和完整 serving 集成。进度不足时减少优化轮次和 CUTLASS 深度，保留正确性测试、INT8 PA 正确版本和性能报告。

## 学习记录

| 学习阶段 | 按学习顺序回看 |
|---|---|
| CUDA 与归约 | [线程与 add](2026-10-13-CUDA学习笔记.md) · [warp 归约](2026-11-02-CUDA学习笔记.md) · [多行与 Norm](2026-11-05-CUDA学习笔记.md) |
| SGEMM 分块 | [共享内存分块](2026-11-19-CUDA学习笔记.md) · [1×2 寄存器分块](2026-11-22-CUDA学习笔记.md) · [2×2 与 padding](2026-12-01-CUDA学习笔记.md) |
| 访存流水线 | [寄存器预取](2026-12-03-CUDA学习笔记.md) · [双缓冲](2026-12-07-CUDA学习笔记.md) |
| 混合精度 | [WMMA 入门](2026-12-13-CUDA学习笔记.md) · [单块与 K 维累加](2026-12-15-CUDA学习笔记.md) |

截至 2026-12-15，单 warp 的 V1、V2 在 Linux 容器通过 8 组测试。下一次从 V3 的多 warp 分工开始。支持大矩阵后再接回 SGEMM 做性能对照。

---

[学习目录](README.md)　·　[概念速查](README.md#概念速查)　·　[继续 WMMA →](2026-12-15-CUDA学习笔记.md#下次练习)
