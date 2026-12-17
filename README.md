<div align="center">

# hello-opt

**CUDA 算子开发与优化实验**

从向量加法到 Tensor Core，跟着源码看线程分工、数据复用与实测性能。

[算子地图](#算子地图) · [快速运行](#快速运行) · [SGEMM 实测](#sgemm-实测) · [学习笔记](CUDA_Kernel_Samples/docs/learning/) · [学习计划](CUDA_Kernel_Samples/docs/learning/CUDA高性能算子学习计划.md)

</div>

---

## 算子地图

[hello-kernel](hello-kernel/) 收录个人练习，[CUDA_Kernel_Samples](CUDA_Kernel_Samples/) 提供参考实现和配图。第一次写 CUDA 可以从向量加法开始，先算清一个线程负责哪些元素，再看多个线程如何协作。

| 阶段 | 源码 | 带着问题读笔记 |
| :--- | :--- | :--- |
| 01　逐元素运算 | [Add](hello-kernel/add_op/) · [float4](CUDA_Kernel_Samples/elementwise/add_float4.cu) | [向量长度不是 4 的倍数时，尾部怎么处理？](CUDA_Kernel_Samples/docs/learning/2026-10-13-CUDA学习笔记.md) |
| 02　归约 | [Sum](hello-kernel/reduce_sum_op/) · [Max](hello-kernel/max_op/) | [如何把多个 warp 的局部结果合并成一个值？](CUDA_Kernel_Samples/docs/learning/2026-11-02-CUDA学习笔记.md) |
| 03　行级运算 | [Softmax](hello-kernel/softmax_op/) · [RMSNorm](hello-kernel/RMSNorm_op/) · [LayerNorm](hello-kernel/layernorm_op/) | [一行数据比线程数更长时，如何分配工作？](CUDA_Kernel_Samples/docs/learning/2026-11-05-CUDA学习笔记.md) |
| 04　FP32 矩阵乘法 | [SGEMM 七个版本](hello-kernel/sgemm_op/sgemm_op.cu) | [为什么给共享内存多留一列会影响性能？](CUDA_Kernel_Samples/docs/learning/2026-12-01-CUDA学习笔记.md) |
| 05　Tensor Core | [WMMA](hello-kernel/sgemm_op/sgemm_op_wmma.cu) | [同一个累加器如何跨多个 K 分块累加？](CUDA_Kernel_Samples/docs/learning/2026-12-15-CUDA学习笔记.md) |

更多示例　[设备信息与 cuBLAS](CUDA_Kernel_Samples/example/) · [矩阵转置](CUDA_Kernel_Samples/transpose/) · [GEMV](CUDA_Kernel_Samples/gemv/) · [SGEMM 图解](CUDA_Kernel_Samples/sgemm/)

## 快速运行

以 FP32 矩阵乘法为例。准备好 NVIDIA GPU、驱动、CUDA Toolkit（含 `nvcc`）、兼容的 C++ 编译器和 CMake 3.18 或更高版本。

> [构建配置](hello-kernel/sgemm_op/CMakeLists.txt) 将 `CMAKE_CUDA_ARCHITECTURES` 设为 `86`。如果目标 GPU 需要其他架构，请先修改该文件中的值。

在 Linux 或已配置 CUDA 的 WSL 环境中运行以下命令。已有本地仓库时，直接从仓库根目录执行两条 `cmake` 命令和最后一条运行命令。

```bash
git clone https://github.com/keilove/hello-opt.git
cd hello-opt

cmake -S hello-kernel/sgemm_op -B build/sgemm -DCMAKE_BUILD_TYPE=Release
cmake --build build/sgemm --target sgemm_op -j
./build/sgemm/sgemm_op
```

程序先检查七个版本的计算结果，覆盖非整块尺寸和多 block 场景。基础检查通过后，再对边长为 256、512 和 1024 的方阵计时。

<details>
<summary>运行 Tensor Core 练习（需要支持相应 WMMA 指令的 GPU）</summary>

沿用上面生成的构建目录，编译另一个目标。

```bash
cmake --build build/sgemm --target sgemm_op_wmma -j
./build/sgemm/sgemm_op_wmma
```

</details>

## SGEMM 实测

计算 `C = A × B`，其中 `A[M, K]`、`B[K, N]` 和 `C[M, N]` 均使用 FP32。练习中线程的 x 维对应输出行 i，y 维对应输出列 j。

**在这轮实验中，寄存器预取版在三个尺寸上都最快。** 当 `M = N = K = 1024` 时，它相对朴素版加速约 **4.70 倍**。再加入双缓冲后，平均耗时反而增加了 **6.12%**。

| 实现 | 256³ · ms | 512³ · ms | 1024³ · ms |
| :--- | ---: | ---: | ---: |
| 朴素实现 | 0.2281 | 1.2517 | 9.9712 |
| [共享内存分块](CUDA_Kernel_Samples/docs/learning/2026-11-19-CUDA学习笔记.md) | 0.1153 | 0.6157 | 4.8752 |
| [1×2 寄存器分块](CUDA_Kernel_Samples/docs/learning/2026-11-22-CUDA学习笔记.md) | 0.0990 | 0.4828 | 3.6800 |
| 2×2 寄存器分块 | 0.0833 | 0.3400 | 2.6092 |
| [共享内存 padding](CUDA_Kernel_Samples/docs/learning/2026-12-01-CUDA学习笔记.md) | 0.0677 | 0.2694 | 2.1323 |
| **[寄存器预取](CUDA_Kernel_Samples/docs/learning/2026-12-03-CUDA学习笔记.md)** | **0.0654** | **0.2651** | **2.1194** |
| [双缓冲](CUDA_Kernel_Samples/docs/learning/2026-12-07-CUDA学习笔记.md) | 0.0673 | 0.2706 | 2.2490 |

每列表示一组 `M = N = K` 的方阵。各版本使用相同输入和 16×16 线程块，预热 50 次后用 CUDA Event 计时 200 次取平均。计时不含内存分配、主机与设备间的数据传输、CPU 参考计算和结果验证。

[查看原始数据与交替计时记录 →](CUDA_Kernel_Samples/docs/learning/2026-12-07-CUDA学习笔记.md)

## 参考与许可

`CUDA_Kernel_Samples/` 基于 [Tongkaio/CUDA_Kernel_Samples](https://github.com/Tongkaio/CUDA_Kernel_Samples)，保留了原项目的 [MIT 许可证与版权声明](CUDA_Kernel_Samples/LICENSE)。
