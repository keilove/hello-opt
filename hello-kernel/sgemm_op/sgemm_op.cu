#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// 行优先连续存储：A[M,K] * B[K,N] = C[M,N]，要求 M,N,K > 0。
// 先学习 C=AB，不包含通用 GEMM 中的 alpha/beta 或转置选项。
void matmul_cpu(const float* A, const float* B, float* C,
                int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            // 每个输出元素都重新清零；reference 使用 double 累加。
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                // i 是 C 的行，j 是 C 的列，k 遍历乘加维度。
                // A[i,k]、B[k,j] 相乘，再累加到 C[i,j]。
                size_t a_index = static_cast<size_t>(i) * K + k;
                size_t b_index = static_cast<size_t>(k) * N + j;
                sum += static_cast<double>(A[a_index]) * B[b_index];
            }
            C[static_cast<size_t>(i) * N + j] = static_cast<float>(sum);
        }
    }
}

bool check_case(const char* name, const float* A, const float* B,
                const float* expected, int M, int N, int K) {
    size_t count = static_cast<size_t>(M) * N;
    float* C = new float[count];
    // NaN 填充帮助发现输出遗漏。
    for (size_t i = 0; i < count; ++i) C[i] = NAN;
    matmul_cpu(A, B, C, M, N, K);
    bool passed = true;
    printf("%s: M=%d, N=%d, K=%d\n", name, M, N, K);
    for (int i = 0; i < M; ++i) {
        printf("  ");
        for (int j = 0; j < N; ++j) {
            size_t c_index = static_cast<size_t>(i) * N + j;
            printf("%9.4f ", C[c_index]);
            if (!isfinite(C[c_index]) || fabs(static_cast<double>(C[c_index]) - expected[c_index]) >
                1e-6 + 1e-6 * fabs(expected[c_index])) passed = false;
        }
        printf("\n");
    }
    printf("  %s\n", passed ? "PASS" : "FAIL");
    delete[] C;
    return passed;
}

#include <cuda_runtime.h>
#include <cuda_pipeline.h>

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

// naive GPU：一个线程计算 C 的一个元素，x 对应行 i，y 对应列 j。
// 行优先布局 A[M,K]、B[K,N]、C[M,N]；仅计算 C=AB。
// 基线：每线程计算一个 C，直接读取全局 A/B，不使用共享内存复用。
// 用于正确性和性能对照；固定 x 对应行、y 对应列。
__global__ void matmul_gpu_naive(const float* A, const float* B, float* C,
                                 int M, int N, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; // x 对应行
    int j = blockIdx.y * blockDim.y + threadIdx.y; // y 对应列
    // 边缘 block 可能覆盖矩阵外的区域；这里没有 block 同步，可以直接返回。
    if (i >= M || j >= N) return;

    float sum = 0.0f;  // 每个线程独立的寄存器累加器。
    for (int k = 0; k < K; ++k) {
        size_t a_index = static_cast<size_t>(i) * K + k;
        size_t b_index = static_cast<size_t>(k) * N + j;
        sum += A[a_index] * B[b_index];
    }
    // 不同线程写不同元素，无需 atomicAdd 或 __syncthreads。
    size_t c_index = static_cast<size_t>(i) * N + j;
    C[c_index] = sum;
}

// 分块学习版本：固定 16x16 线程，x 对应行 i、y 对应列 j。
// 每轮每线程各搬一个 A/B 元素；同一子块被 block 内不同线程复用。
// 优化点：合作加载 A/B 到共享内存，供 block 内多个线程重复使用。
// 每线程一个输出，block 覆盖 16x16；用两次同步保护每轮子块。
__global__ void matmul_gpu_tiled(const float* A, const float* B, float* C,
                                int M, int N, int K) {
    const int tile_size = 16;
    int local_i = threadIdx.x;
    int local_j = threadIdx.y;
    int i = blockIdx.x * tile_size + local_i;
    int j = blockIdx.y * tile_size + local_j;
    __shared__ float shared_A[16][16];
    __shared__ float shared_B[16][16];
    float sum = 0.0f;
    int tile_count = (K + tile_size - 1) / tile_size;

    // 不能在这里按 i/j 越界提前 return：所有线程都要加载数据和同步。
    for (int tile = 0; tile < tile_count; ++tile) {
        int a_k = tile * tile_size + local_j;
        int b_k = tile * tile_size + local_i;
        // A 子块的坐标 [local_i,local_j] 对应 A[i,a_k]。
        shared_A[local_i][local_j] = (i < M && a_k < K)
            ? A[static_cast<size_t>(i) * K + a_k] : 0.0f;
        // B 子块的坐标 [local_i,local_j] 对应 B[b_k,j]。
        shared_B[local_i][local_j] = (b_k < K && j < N)
            ? B[static_cast<size_t>(b_k) * N + j] : 0.0f;
        __syncthreads();  // 等待整块 A/B 搬好，才能读取其他线程写入的数据。

        for (int k = 0; k < tile_size; ++k) {
            sum += shared_A[local_i][k] * shared_B[k][local_j];
        }
        __syncthreads();  // 等待全部线程用完，才可覆盖共享内存加载下一块。
    }
    if (i < M && j < N) {
        C[static_cast<size_t>(i) * N + j] = sum;
    }
}
// 寄存器分块：仍用 16x16 线程，但每线程计算同一行两个输出。
// block 覆盖 C 的 16x32 区域；x 对应行，y 对应列。
// sum0/sum1 是线程私有累加器，通常分配到不同寄存器，不是共享寄存器。
// 优化点：每线程两个输出，用两个寄存器累加器复用同一个 A 操作数。
// block 覆盖 16x32，共享内存 A[16][16]、B[16][32]；代价是更多资源。
__global__ void matmul_gpu_register_tiled(const float* A, const float* B, float* C,
                                         int M, int N, int K) {
    const int tile_size = 16;
    const int output_columns = 32;
    int local_i = threadIdx.x;
    int local_j = threadIdx.y;
    int i = blockIdx.x * tile_size + local_i;
    int j0 = blockIdx.y * output_columns + local_j;
    int j1 = j0 + tile_size;
    __shared__ float shared_A[16][16];
    __shared__ float shared_B[16][32];
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    int tile_count = (K + tile_size - 1) / tile_size;

    // 越界输出线程仍需合作加载并参与同步，不能提前退出。
    for (int tile = 0; tile < tile_count; ++tile) {
        int a_k = tile * tile_size + local_j;
        int b_k = tile * tile_size + local_i;
        // 每线程搬 1 个 A 元素、2 个 B 元素；越界位置补零。
        shared_A[local_i][local_j] = (i < M && a_k < K)
            ? A[static_cast<size_t>(i) * K + a_k] : 0.0f;
        shared_B[local_i][local_j] = (b_k < K && j0 < N)
            ? B[static_cast<size_t>(b_k) * N + j0] : 0.0f;
        shared_B[local_i][local_j + tile_size] = (b_k < K && j1 < N)
            ? B[static_cast<size_t>(b_k) * N + j1] : 0.0f;
        __syncthreads();  // 等 A 和两部分 B 都搬好。

        for (int k = 0; k < tile_size; ++k) {
            // a 读入寄存器后用于两次乘加，两个 C 的部分和分别累加。
            float a = shared_A[local_i][k];
            float b0 = shared_B[k][local_j];
            float b1 = shared_B[k][local_j + tile_size];
            sum0 += a * b0;
            sum1 += a * b1;
        }
        __syncthreads();  // 所有线程用完后才能覆盖成下一轮子块。
    }
    // 两列分别检查，第二列可能越界而第一列仍有效。
    if (i < M && j0 < N) C[static_cast<size_t>(i) * N + j0] = sum0;
    if (i < M && j1 < N) C[static_cast<size_t>(i) * N + j1] = sum1;
}
// 二维寄存器分块：固定 16x16 线程，一个线程负责四个输出。
// block 输出区域为 32 行 x 32 列，K 每轮处理 16 项；仍然 x 对应行、y 对应列。
// 优化点：每线程四个输出，两个 A 和两个 B 操作数复用于四次乘加。
// block 覆盖 32x32，四个私有累加器；提高复用但增加寄存器需求。
__global__ void matmul_gpu_register_tiled_2x2(const float* A, const float* B, float* C,
                                             int M, int N, int K) {
    const int tile_k = 16;
    const int output_rows = 32;
    const int output_columns = 32;
    const int row_spacing = 16;
    const int column_spacing = 16;
    int local_i = threadIdx.x;
    int local_j = threadIdx.y;
    int i0 = blockIdx.x * output_rows + local_i;
    int i1 = i0 + row_spacing;
    int j0 = blockIdx.y * output_columns + local_j;
    int j1 = j0 + column_spacing;
    __shared__ float shared_A[32][16];
    __shared__ float shared_B[16][32];
    // 四个线程私有累加器，通常位于不同寄存器，跨所有 K 分块累加。
    float sum00 = 0.0f;
    float sum01 = 0.0f;
    float sum10 = 0.0f;
    float sum11 = 0.0f;
    int tile_count = (K + tile_k - 1) / tile_k;

    // 即使部分输出越界，也必须参与合作加载及两次同步，不能提前 return。
    for (int tile = 0; tile < tile_count; ++tile) {
        int a_k = tile * tile_k + local_j;
        int b_k = tile * tile_k + local_i;
        // 每线程搬两行 A 中各一个元素，覆盖整个 32x16 的 A 子块。
        shared_A[local_i][local_j] = (i0 < M && a_k < K)
            ? A[static_cast<size_t>(i0) * K + a_k] : 0.0f;
        shared_A[local_i + row_spacing][local_j] = (i1 < M && a_k < K)
            ? A[static_cast<size_t>(i1) * K + a_k] : 0.0f;
        // 每线程搬两列 B 中各一个元素，覆盖整个 16x32 的 B 子块。
        shared_B[local_i][local_j] = (b_k < K && j0 < N)
            ? B[static_cast<size_t>(b_k) * N + j0] : 0.0f;
        shared_B[local_i][local_j + column_spacing] = (b_k < K && j1 < N)
            ? B[static_cast<size_t>(b_k) * N + j1] : 0.0f;
        __syncthreads(); // 数据搬齐后，才能读取其他线程的元素。

        for (int k = 0; k < tile_k; ++k) {
            float a0 = shared_A[local_i][k];
            float a1 = shared_A[local_i + row_spacing][k];
            float b0 = shared_B[k][local_j];
            float b1 = shared_B[k][local_j + column_spacing];
            // 两个 A、两个 B 操作数，组合成四项乘加。
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
        __syncthreads(); // 所有线程使用完本轮数据，才可覆盖加载下一轮。
    }
    // 四个输出分别检查，覆盖第二行/第二列单独越界的情况。
    if (i0 < M && j0 < N) C[static_cast<size_t>(i0) * N + j0] = sum00;
    if (i0 < M && j1 < N) C[static_cast<size_t>(i0) * N + j1] = sum01;
    if (i1 < M && j0 < N) C[static_cast<size_t>(i1) * N + j0] = sum10;
    if (i1 < M && j1 < N) C[static_cast<size_t>(i1) * N + j1] = sum11;
}
// 优化点：在 2x2 寄存器分块上，将 shared_A 行宽补到 17，分散读取 bank。
// 保持 K 分块长度 16 和数值计算不变，仅改变 A 的共享布局，多用 128 字节。
__global__ void matmul_gpu_register_tiled_2x2_padding(const float* A, const float* B, float* C,
                                             int M, int N, int K) {
    const int tile_k = 16;
    const int output_rows = 32;
    const int output_columns = 32;
    const int row_spacing = 16;
    const int column_spacing = 16;
    int local_i = threadIdx.x;
    int local_j = threadIdx.y;
    int i0 = blockIdx.x * output_rows + local_i;
    int i1 = i0 + row_spacing;
    int j0 = blockIdx.y * output_columns + local_j;
    int j1 = j0 + column_spacing;
    // 物理行宽从 16 变为 17，逻辑上每行仍只存 16 个有效元素。
    // 固定 k 时 bank=(local_i*17+k)%32，分散原来跨行读取的冲突。
    // 只优化特定读取模式，不宣称所有共享内存访问均无冲突。
    __shared__ float shared_A[32][17];
    __shared__ float shared_B[16][32];
    // 四个线程私有累加器，通常位于不同寄存器，跨所有 K 分块累加。
    float sum00 = 0.0f;
    float sum01 = 0.0f;
    float sum10 = 0.0f;
    float sum11 = 0.0f;
    int tile_count = (K + tile_k - 1) / tile_k;

    // 即使部分输出越界，也必须参与合作加载及两次同步，不能提前 return。
    for (int tile = 0; tile < tile_count; ++tile) {
        int a_k = tile * tile_k + local_j;
        int b_k = tile * tile_k + local_i;
        // 每线程搬两行 A 中各一个元素，覆盖整个 32x16 的 A 子块。
        shared_A[local_i][local_j] = (i0 < M && a_k < K)
            ? A[static_cast<size_t>(i0) * K + a_k] : 0.0f;
        shared_A[local_i + row_spacing][local_j] = (i1 < M && a_k < K)
            ? A[static_cast<size_t>(i1) * K + a_k] : 0.0f;
        // 每线程搬两列 B 中各一个元素，覆盖整个 16x32 的 B 子块。
        shared_B[local_i][local_j] = (b_k < K && j0 < N)
            ? B[static_cast<size_t>(b_k) * N + j0] : 0.0f;
        shared_B[local_i][local_j + column_spacing] = (b_k < K && j1 < N)
            ? B[static_cast<size_t>(b_k) * N + j1] : 0.0f;
        __syncthreads(); // 数据搬齐后，才能读取其他线程的元素。

        for (int k = 0; k < tile_k; ++k) {
            float a0 = shared_A[local_i][k];
            float a1 = shared_A[local_i + row_spacing][k];
            float b0 = shared_B[k][local_j];
            float b1 = shared_B[k][local_j + column_spacing];
            // 两个 A、两个 B 操作数，组合成四项乘加。
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
        __syncthreads(); // 所有线程使用完本轮数据，才可覆盖加载下一轮。
    }
    // 四个输出分别检查，覆盖第二行/第二列单独越界的情况。
    if (i0 < M && j0 < N) C[static_cast<size_t>(i0) * N + j0] = sum00;
    if (i0 < M && j1 < N) C[static_cast<size_t>(i0) * N + j1] = sum01;
    if (i1 < M && j0 < N) C[static_cast<size_t>(i1) * N + j0] = sum10;
    if (i1 < M && j1 < N) C[static_cast<size_t>(i1) * N + j1] = sum11;
}

// 优化点：在计算当前 K 子块前，提前读取下一块的两个 A 值和两个 B 值。
// 复用 padding 版的一组共享数组，在两次 block 同步之间写入预取值。
__global__ void matmul_gpu_register_prefetch(const float* A, const float* B, float* C,
                                             int M, int N, int K) {
    const int tile_k = 16;
    const int output_rows = 32;
    const int output_columns = 32;
    const int row_spacing = 16;
    const int column_spacing = 16;
    int local_i = threadIdx.x;
    int local_j = threadIdx.y;
    int i0 = blockIdx.x * output_rows + local_i;
    int i1 = i0 + row_spacing;
    int j0 = blockIdx.y * output_columns + local_j;
    int j1 = j0 + column_spacing;
    // 物理行宽从 16 变为 17，逻辑上每行仍只存 16 个有效元素。
    // 固定 k 时 bank=(local_i*17+k)%32，分散原来跨行读取的冲突。
    // 只优化特定读取模式，不宣称所有共享内存访问均无冲突。
    __shared__ float shared_A[32][17];
    __shared__ float shared_B[16][32];
    // 四个线程私有累加器，通常位于不同寄存器，跨所有 K 分块累加。
    float sum00 = 0.0f;
    float sum01 = 0.0f;
    float sum10 = 0.0f;
    float sum11 = 0.0f;
    int tile_count = 1 + (K - 1) / tile_k;

    // 首块直接装入共享内存。A 的 K 坐标为 local_j，B 的 K 坐标为 local_i。
    // 每线程搬两行 A 中各一个元素，覆盖整个 32x16 的 A 子块。
    shared_A[local_i][local_j] = (i0 < M && local_j < K)
        ? A[static_cast<size_t>(i0) * K + local_j] : 0.0f;
    shared_A[local_i + row_spacing][local_j] = (i1 < M && local_j < K)
        ? A[static_cast<size_t>(i1) * K + local_j] : 0.0f;
    // 每线程搬两列 B 中各一个元素，覆盖整个 16x32 的 B 子块。
    shared_B[local_i][local_j] = (local_i < K && j0 < N)
        ? B[static_cast<size_t>(local_i) * N + j0] : 0.0f;
    shared_B[local_i][local_j + column_spacing] = (local_i < K && j1 < N)
        ? B[static_cast<size_t>(local_i) * N + j1] : 0.0f;
    __syncthreads(); // 数据搬齐后，才能读取其他线程的元素。

    for (int tile = 0; tile < tile_count; ++tile) {
        int next_tile = tile + 1;
        bool has_next = next_tile < tile_count;  // 整个 block 一致
        float next_a0, next_a1, next_b0, next_b1;
        if (has_next) {
            // 下一块先放在线程私有变量中；共享内存仍保存当前块。
            int next_a_k = next_tile * tile_k + local_j;
            int next_b_k = next_tile * tile_k + local_i;
            next_a0 = (i0 < M && next_a_k < K)
                ? A[static_cast<size_t>(i0) * K + next_a_k] : 0.0f;
            next_a1 = (i1 < M && next_a_k < K)
                ? A[static_cast<size_t>(i1) * K + next_a_k] : 0.0f;
            next_b0 = (next_b_k < K && j0 < N)
                ? B[static_cast<size_t>(next_b_k) * N + j0] : 0.0f;
            next_b1 = (next_b_k < K && j1 < N)
                ? B[static_cast<size_t>(next_b_k) * N + j1] : 0.0f;
        }

        for (int k = 0; k < tile_k; ++k) {
            float a0 = shared_A[local_i][k];
            float a1 = shared_A[local_i + row_spacing][k];
            float b0 = shared_B[k][local_j];
            float b1 = shared_B[k][local_j + column_spacing];
            // 两个 A、两个 B 操作数，组合成四项乘加。
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }

        if (has_next) {
            __syncthreads();  // 所有线程用完当前块，才可以覆盖。
            shared_A[local_i][local_j] = next_a0;
            shared_A[local_i + row_spacing][local_j] = next_a1;
            shared_B[local_i][local_j] = next_b0;
            shared_B[local_i][local_j + column_spacing] = next_b1;
            __syncthreads();  // 预取值全部写好后，下一轮才开始读取。
        }
    }
    // 四个输出分别检查，覆盖第二行/第二列单独越界的情况。
    if (i0 < M && j0 < N) C[static_cast<size_t>(i0) * N + j0] = sum00;
    if (i0 < M && j1 < N) C[static_cast<size_t>(i0) * N + j1] = sum01;
    if (i1 < M && j0 < N) C[static_cast<size_t>(i1) * N + j0] = sum10;
    if (i1 < M && j1 < N) C[static_cast<size_t>(i1) * N + j1] = sum11;
}

// 优化点：两份共享缓冲区交替使用，异步搬运下一块时计算当前块。
// 每线程四个输出，A 保留 padding；代价是共享数组占用增至 8448 字节。
__global__ void matmul_gpu_double_buffer(const float* A, const float* B, float* C,
                                        int M, int N, int K) {
    const int tile_k = 16;
    const int output_rows = 32;
    const int output_columns = 32;
    const int row_spacing = 16;
    const int column_spacing = 16;
    int local_i = threadIdx.x;
    int local_j = threadIdx.y;
    int i0 = blockIdx.x * output_rows + local_i;
    int i1 = i0 + row_spacing;
    int j0 = blockIdx.y * output_columns + local_j;
    int j1 = j0 + column_spacing;
    __shared__ float shared_A[2][32][17];
    __shared__ float shared_B[2][16][32];
    float sum00 = 0.0f;
    float sum01 = 0.0f;
    float sum10 = 0.0f;
    float sum11 = 0.0f;
    int tile_count = 1 + (K - 1) / tile_k;

    // 先把第 0 块完整放入缓冲区 0，所有线程都参与加载和同步。
    shared_A[0][local_i][local_j] = (i0 < M && local_j < K)
        ? A[static_cast<size_t>(i0) * K + local_j] : 0.0f;
    shared_A[0][local_i + row_spacing][local_j] = (i1 < M && local_j < K)
        ? A[static_cast<size_t>(i1) * K + local_j] : 0.0f;
    shared_B[0][local_i][local_j] = (local_i < K && j0 < N)
        ? B[static_cast<size_t>(local_i) * N + j0] : 0.0f;
    shared_B[0][local_i][local_j + column_spacing] = (local_i < K && j1 < N)
        ? B[static_cast<size_t>(local_i) * N + j1] : 0.0f;
    __syncthreads();

    for (int tile = 0; tile < tile_count; ++tile) {
        int current_buffer = tile % 2;
        int next_buffer = 1 - current_buffer;
        int next_tile = tile + 1;
        bool has_next = next_tile < tile_count;  // 整个 block 一致
        if (has_next) {
            int next_a_k = next_tile * tile_k + local_j;
            int next_b_k = next_tile * tile_k + local_i;
            // 每次复制一个 float，源和目标都满足 4 字节对齐。
            // 越界分支直接写零，避免构造并读取无效的全局地址。
            if (i0 < M && next_a_k < K) {
                __pipeline_memcpy_async(&shared_A[next_buffer][local_i][local_j],
                    &A[static_cast<size_t>(i0) * K + next_a_k], sizeof(float));
            } else {
                shared_A[next_buffer][local_i][local_j] = 0.0f;
            }
            if (i1 < M && next_a_k < K) {
                __pipeline_memcpy_async(&shared_A[next_buffer][local_i + row_spacing][local_j],
                    &A[static_cast<size_t>(i1) * K + next_a_k], sizeof(float));
            } else {
                shared_A[next_buffer][local_i + row_spacing][local_j] = 0.0f;
            }
            if (next_b_k < K && j0 < N) {
                __pipeline_memcpy_async(&shared_B[next_buffer][local_i][local_j],
                    &B[static_cast<size_t>(next_b_k) * N + j0], sizeof(float));
            } else {
                shared_B[next_buffer][local_i][local_j] = 0.0f;
            }
            if (next_b_k < K && j1 < N) {
                __pipeline_memcpy_async(&shared_B[next_buffer][local_i][local_j + column_spacing],
                    &B[static_cast<size_t>(next_b_k) * N + j1], sizeof(float));
            } else {
                shared_B[next_buffer][local_i][local_j + column_spacing] = 0.0f;
            }
            __pipeline_commit();  // 将本线程为下一块发出的复制提交为一个批次。 复制进行期间 计算当前块
        }

        // 复制目标是 next_buffer，这段乘加只读取 current_buffer。
        for (int k = 0; k < tile_k; ++k) {
            float a0 = shared_A[current_buffer][local_i][k];
            float a1 = shared_A[current_buffer][local_i + row_spacing][k];
            float b0 = shared_B[current_buffer][k][local_j];
            float b1 = shared_B[current_buffer][k][local_j + column_spacing];
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }

        if (has_next) {
            __pipeline_wait_prior(0);  // 等待本线程提交的异步复制完成。
            // 通过下面的 block 屏障后，下一块已全部写好，当前块已全部读完。
            // 下一轮可读下一块，并将更后面的块写进刚用完的缓冲区。
            __syncthreads();
        }
    }
    if (i0 < M && j0 < N) C[static_cast<size_t>(i0) * N + j0] = sum00;
    if (i0 < M && j1 < N) C[static_cast<size_t>(i0) * N + j1] = sum01;
    if (i1 < M && j0 < N) C[static_cast<size_t>(i1) * N + j0] = sum10;
    if (i1 < M && j1 < N) C[static_cast<size_t>(i1) * N + j1] = sum11;
}

static const char* const version_names[] = {
    "naive", "tiled", "register_tiled", "register_tiled_2x2",
    "register_tiled_2x2_padding", "register_prefetch", "double_buffer"
};
static constexpr int version_count = sizeof(version_names) / sizeof(version_names[0]);

bool check_gpu_case(const char* name, const float* A, const float* B,
                    int M, int N, int K) {
    size_t a_bytes = static_cast<size_t>(M) * K * sizeof(float);
    size_t b_bytes = static_cast<size_t>(K) * N * sizeof(float);
    size_t count = static_cast<size_t>(M) * N;
    size_t c_bytes = count * sizeof(float);
    float* reference = new float[count];
    float* output = new float[count];
    matmul_cpu(A, B, reference, M, N, K);
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    check_cuda(cudaMalloc(&d_A, a_bytes));
    check_cuda(cudaMalloc(&d_B, b_bytes));
    check_cuda(cudaMalloc(&d_C, c_bytes));
    check_cuda(cudaMemcpy(d_A, A, a_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_B, B, b_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_C, 0xff, c_bytes));  // NaN 填充，发现漏写。

    int block_size_x = 16;
    int block_size_y = 16;
    int grid_size_x = (M + block_size_x - 1) / block_size_x; // 覆盖 M 行
    int grid_size_y = (N + block_size_y - 1) / block_size_y; // 覆盖 N 列
    dim3 block_size(block_size_x, block_size_y);
    dim3 grid_size(grid_size_x, grid_size_y);
    bool passed = true;
    for (int version = 0; version < version_count; ++version) {
        const char* version_name = version_names[version];
        // 输出块尺寸：前两版 16x16，第三版 16x32，其余 32x32；线程均为 16x16。
        int rows_per_block = version >= 3 ? 32 : block_size_x;
        int columns_per_block = version >= 2 ? 32 : block_size_y;
        grid_size_x = (M + rows_per_block - 1) / rows_per_block;
        grid_size_y = (N + columns_per_block - 1) / columns_per_block;
        grid_size = dim3(grid_size_x, grid_size_y);
        check_cuda(cudaMemset(d_C, 0xff, c_bytes)); // 每版单独填充，避免旧输出掩盖漏写。
        if (version == 0) {
            matmul_gpu_naive<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        } else if (version == 1) {
            matmul_gpu_tiled<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        } else if (version == 2) {
            matmul_gpu_register_tiled<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        } else if (version == 3) {
            matmul_gpu_register_tiled_2x2<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        } else if (version == 4) {
            matmul_gpu_register_tiled_2x2_padding<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        } else if (version == 5) {
            matmul_gpu_register_prefetch<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        } else {
            matmul_gpu_double_buffer<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
        }
        check_cuda(cudaGetLastError());
        check_cuda(cudaMemcpy(output, d_C, c_bytes, cudaMemcpyDeviceToHost));
        bool version_passed = true;
        double max_error = 0.0;
        for (size_t index = 0; index < count; ++index) {
            double error = fabs(static_cast<double>(output[index]) - reference[index]);
            if (!isfinite(output[index]) || error > 1e-4 + 1e-4 * fabs(reference[index])) {
                if (version_passed) fprintf(stderr, "%s %s mismatch at i=%zu j=%zu: GPU=%g CPU=%g\n",
                    version_name, name, index / N, index % N, output[index], reference[index]);
                version_passed = false;
            }
            max_error = fmax(max_error, error);
        }
        printf("GPU %s %s: M=%d, N=%d, K=%d, grid=(%d,%d), block=(%d,%d), max_error=%.3g, %s\n",
               version_name, name, M, N, K, grid_size_x, grid_size_y,
               block_size_x, block_size_y, max_error, version_passed ? "PASS" : "FAIL");
        passed = passed && version_passed;
    }
    check_cuda(cudaFree(d_A));
    check_cuda(cudaFree(d_B));
    check_cuda(cudaFree(d_C));
    delete[] reference;
    delete[] output;
    return passed;
}
// 独立 benchmark：相同输入/线程配置，对比 naive、tiled、register_tiled、register_tiled_2x2、padding、寄存器预取及双缓冲。
// CPU reference、分配、H2D/D2H、结果检查均不计入 Event 区间。
bool benchmark_matmul(int M, int N, int K) {
    size_t a_count = static_cast<size_t>(M) * K;
    size_t b_count = static_cast<size_t>(K) * N;
    size_t c_count = static_cast<size_t>(M) * N;
    float* A = new float[a_count];
    float* B = new float[b_count];
    float* reference = new float[c_count];
    float* output = new float[c_count];
    for (size_t index = 0; index < a_count; ++index) {
        A[index] = static_cast<float>(static_cast<int>((index * 17 + index / K) % 101) - 50) / 64.0f;
    }
    for (size_t index = 0; index < b_count; ++index) {
        B[index] = static_cast<float>(static_cast<int>((index * 13 + index / N) % 97) - 48) / 64.0f;
    }
    printf("\nBenchmark M=%d, N=%d, K=%d: computing CPU reference...\n", M, N, K);
    fflush(stdout); // 大矩阵 CPU reference 可能需要等待，这部分不计时。
    matmul_cpu(A, B, reference, M, N, K);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    check_cuda(cudaMalloc(&d_A, a_count * sizeof(float)));
    check_cuda(cudaMalloc(&d_B, b_count * sizeof(float)));
    check_cuda(cudaMalloc(&d_C, c_count * sizeof(float)));
    check_cuda(cudaMemcpy(d_A, A, a_count * sizeof(float), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_B, B, b_count * sizeof(float), cudaMemcpyHostToDevice));

    // 保留当前约定：x 对应 M 行，y 对应 N 列。
    int block_size_x = 16;
    int block_size_y = 16;
    int grid_size_x = (M + block_size_x - 1) / block_size_x;
    int grid_size_y = (N + block_size_y - 1) / block_size_y;
    dim3 block_size(block_size_x, block_size_y);
    dim3 grid_size(grid_size_x, grid_size_y);
    const int warmup_repeat = 50;
    const int repeat = 200;
    float average_ms[version_count] = {};
    bool passed = true;
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));

    for (int version = 0; version < version_count; ++version) {
        const char* version_name = version_names[version];
        // 输出块尺寸：前两版 16x16，第三版 16x32，其余 32x32；线程均为 16x16。
        int rows_per_block = version >= 3 ? 32 : block_size_x;
        int columns_per_block = version >= 2 ? 32 : block_size_y;
        grid_size_x = (M + rows_per_block - 1) / rows_per_block;
        grid_size_y = (N + columns_per_block - 1) / columns_per_block;
        grid_size = dim3(grid_size_x, grid_size_y);
        // 小型 host 辅助函数：只负责选择并提交 kernel，不进行同步。
        auto launch = [&]() {
            if (version == 0) {
                matmul_gpu_naive<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            } else if (version == 1) {
                matmul_gpu_tiled<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            } else if (version == 2) {
                matmul_gpu_register_tiled<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            } else if (version == 3) {
                matmul_gpu_register_tiled_2x2<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            } else if (version == 4) {
                matmul_gpu_register_tiled_2x2_padding<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            } else if (version == 5) {
                matmul_gpu_register_prefetch<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            } else {
                matmul_gpu_double_buffer<<<grid_size, block_size>>>(d_A, d_B, d_C, M, N, K);
            }
        };

        // 每个版本先单独验证，防止前一版本留下的结果掩盖漏写。
        check_cuda(cudaMemset(d_C, 0xff, c_count * sizeof(float)));
        launch();
        check_cuda(cudaGetLastError());
        check_cuda(cudaMemcpy(output, d_C, c_count * sizeof(float), cudaMemcpyDeviceToHost));
        auto validate = [&]() {
            for (size_t index = 0; index < c_count; ++index) {
                double error = fabs(static_cast<double>(output[index]) - reference[index]);
                if (!isfinite(output[index]) || error > 1e-4 + 1e-4 * fabs(reference[index])) {
                    fprintf(stderr, "Benchmark %s mismatch at i=%zu j=%zu: GPU=%g CPU=%g\n",
                            version_name, index / N, index % N, output[index], reference[index]);
                    return false;
                }
            }
            return true;
        };
        if (!validate()) {
            passed = false;
            break;
        }

        for (int r = 0; r < warmup_repeat; ++r) launch();
        check_cuda(cudaGetLastError());
        check_cuda(cudaEventRecord(stop));
        check_cuda(cudaEventSynchronize(stop));

        check_cuda(cudaEventRecord(start));
        for (int r = 0; r < repeat; ++r) launch();
        check_cuda(cudaEventRecord(stop));
        check_cuda(cudaGetLastError());
        check_cuda(cudaEventSynchronize(stop));
        float total_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&total_ms, start, stop));
        average_ms[version] = total_ms / repeat;

        // 再检查正式运行后的输出，拷贝和比较都在计时区间外。
        check_cuda(cudaMemcpy(output, d_C, c_count * sizeof(float), cudaMemcpyDeviceToHost));
        if (!validate() || !isfinite(total_ms) || total_ms <= 0.0f) {
            passed = false;
            break;
        }
        double gflops = 2.0 * M * N * K / (average_ms[version] * 1e6);
        printf("  %s: average=%.6f ms, %.2f GFLOP/s, PASS\n",
               version_name, average_ms[version], gflops);
        // C=AB 每次覆盖所有输出，不需要逐轮清零。
    }
    if (passed) {
        printf("  Speedup (naive/tiled): %.3fx\n", average_ms[0] / average_ms[1]);
        printf("  Speedup (tiled/register_tiled): %.3fx\n", average_ms[1] / average_ms[2]);
        printf("  Speedup (naive/register_tiled): %.3fx\n", average_ms[0] / average_ms[2]);
        printf("  Speedup (register_tiled/register_tiled_2x2): %.3fx\n", average_ms[2] / average_ms[3]);
        printf("  Speedup (naive/register_tiled_2x2): %.3fx\n", average_ms[0] / average_ms[3]);
        printf("  Speedup (register_tiled_2x2/padding): %.3fx\n", average_ms[3] / average_ms[4]);
        printf("  Speedup (naive/padding): %.3fx\n", average_ms[0] / average_ms[4]);
        printf("  Speedup (padding/register_prefetch): %.3fx\n", average_ms[4] / average_ms[5]);
        printf("  Speedup (register_prefetch/double_buffer): %.3fx\n", average_ms[5] / average_ms[6]);
        printf("  Speedup (padding/double_buffer): %.3fx\n", average_ms[4] / average_ms[6]);
    } else {
        fprintf(stderr, "Benchmark failed; no speedup reported.\n");
    }
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(stop));
    check_cuda(cudaFree(d_A));
    check_cuda(cudaFree(d_B));
    check_cuda(cudaFree(d_C));
    delete[] A;
    delete[] B;
    delete[] reference;
    delete[] output;
    return passed;
}
int main() {
    // 手算例：C[0,0]=1*7+2*9+3*11=58。
    const float A[] = {1, 2, 3, 4, 5, 6};
    const float B[] = {7, 8, 9, 10, 11, 12};
    const float expected[] = {58, 64, 139, 154};

    // 非方形输出 [2,3]，帮助发现将 M/N/K 混淆的索引错误。
    const float rect_A[] = {1, -2, 3, 4};
    const float rect_B[] = {2, 0, -1, 1, 3, 2};
    const float rect_expected[] = {0, -6, -5, 10, 12, 5};

    // K=1，两个向量的外积。
    const float outer_A[] = {2, -1};
    const float outer_B[] = {3, 0, -2};
    const float outer_expected[] = {6, 0, -4, -3, 0, 2};

    // 单个输出，覆盖小数和负数乘加。
    const float dot_A[] = {0.5f, -1.0f, 2.0f};
    const float dot_B[] = {2.0f, 3.0f, -0.5f};
    const float dot_expected[] = {-3.0f};

    const float zero_A[] = {0, 0, 0, 0, 0, 0};
    const float zero_expected[] = {0, 0, 0, 0};
    int failures = 0;
    failures += !check_case("hand-calculated", A, B, expected, 2, 2, 3);
    failures += !check_case("rectangular", rect_A, rect_B, rect_expected, 2, 3, 2);
    failures += !check_case("K=1 outer product", outer_A, outer_B, outer_expected, 2, 3, 1);
    failures += !check_case("dot product", dot_A, dot_B, dot_expected, 1, 1, 3);
    failures += !check_case("zero input", zero_A, B, zero_expected, 2, 2, 3);
    printf("CPU matmul: %d/5 cases passed\n", 5 - failures);
    int gpu_failures = 0;
    gpu_failures += !check_gpu_case("hand-calculated", A, B, 2, 2, 3);
    gpu_failures += !check_gpu_case("rectangular", rect_A, rect_B, 2, 3, 2);
    gpu_failures += !check_gpu_case("outer product", outer_A, outer_B, 2, 3, 1);
    gpu_failures += !check_gpu_case("dot product", dot_A, dot_B, 1, 1, 3);
    gpu_failures += !check_gpu_case("zero input", zero_A, B, 2, 2, 3);

    // M,N,K；覆盖 tile 对齐、非对齐、多 block 和单行/单列输出。
    const int shapes[][3] = {{16,16,16}, {17,19,23}, {33,65,31}, {1,19,7}, {17,1,9},
                             {17,31,17}, {17,32,17}, {17,33,17},
                             {31,17,17}, {32,17,17}, {33,17,17},
                             {31,33,23}, {33,31,23}, {65,67,35},
                             // K=32/48/64 检查完整子块交接，49/65/81 检查缓冲区复用后的尾部补零。
                             {33,35,32}, {33,35,48}, {33,35,49},
                             {33,35,64}, {33,35,65}, {33,35,81}};
    for (const auto& shape : shapes) {
        int M = shape[0], N = shape[1], K = shape[2];
        size_t a_count = static_cast<size_t>(M) * K;
        size_t b_count = static_cast<size_t>(K) * N;
        float* matrix_A = new float[a_count];
        float* matrix_B = new float[b_count];
        for (size_t index = 0; index < a_count; ++index) {
            matrix_A[index] = static_cast<float>(static_cast<int>(index % 17) - 8) / 7.0f;
        }
        for (size_t index = 0; index < b_count; ++index) {
            matrix_B[index] = static_cast<float>(static_cast<int>(index % 13) - 6) / 5.0f;
        }
        gpu_failures += !check_gpu_case("boundary/multi-block", matrix_A, matrix_B, M, N, K);
        delete[] matrix_A;
        delete[] matrix_B;
    }
    int case_count = 5 + sizeof(shapes) / sizeof(shapes[0]);
    printf("GPU seven versions (including double_buffer): %d/%d case groups passed\n",
           case_count - gpu_failures, case_count);
    // 只有基础正确性通过后才进入性能测量。
    if (failures != 0 || gpu_failures != 0) return EXIT_FAILURE;
    int benchmark_failures = 0;
    const int benchmark_sizes[] = {256, 512, 1024};
    for (int size : benchmark_sizes) {
        benchmark_failures += !benchmark_matmul(size, size, size);
    }
    return benchmark_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
