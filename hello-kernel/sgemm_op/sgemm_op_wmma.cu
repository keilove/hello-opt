#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <vector>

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

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace wmma = nvcuda::wmma;

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

// V1 只处理一个完整的 16×16×16 子块，三个矩阵均按行连续存储。
constexpr int wmma_m = 16;
constexpr int wmma_n = 16;
constexpr int wmma_k = 16;

// WMMA V1：一个 warp 协作执行 Tensor Core 矩阵乘加，FP16 输入、FP32 累加和输出。
// 直接从全局内存加载 fragment，32 个线程都执行下列操作，无需手动分配 i、j。
__global__ void matmul_gpu_wmma_v1(const half* A, const half* B, float* C) {
    // 1. 每个线程持有矩阵片段的一部分，整个 warp 共同表示完整子块。
    wmma::fragment<wmma::matrix_a, wmma_m, wmma_n, wmma_k, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, wmma_m, wmma_n, wmma_k, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, wmma_m, wmma_n, wmma_k, float> c_frag;

    // 2. 从零开始累加，计算 C = A × B。
    wmma::fill_fragment(c_frag, 0.0f);

    // 3. 行步长以元素为单位。A 每行 K 个 half，B 每行 N 个 half。
    wmma::load_matrix_sync(a_frag, A, wmma_k);
    wmma::load_matrix_sync(b_frag, B, wmma_n);

    // 4. 第一个参数接收结果，最后一个参数提供旧的累加值。
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    // 5. 按行写回 C，每行 N 个 float。
    wmma::store_matrix_sync(C, c_frag, wmma_n, wmma::mem_row_major);
}

// WMMA V2：一个 warp 仍计算 C[16,16]，沿 K 方向每轮处理 16 项。
// 复用同一个 FP32 累加器，所有子块算完后只写回一次。要求 K 是 16 的正整数倍。
__global__ void matmul_gpu_wmma_v2(const half* A, const half* B, float* C, int K) {
    wmma::fragment<wmma::matrix_a, wmma_m, wmma_n, wmma_k, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, wmma_m, wmma_n, wmma_k, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, wmma_m, wmma_n, wmma_k, float> c_frag;

    // wmma_k 是每次 MMA 的内积长度，K 是完整矩阵的内积长度。
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k = 0; k < K; k += wmma_k) {
        // A[16,K] 向右移动 k 列，起点 A[0,k]，原矩阵行步长仍为 K。
        wmma::load_matrix_sync(a_frag, A + k, K);
        // B[K,16] 向下移动 k 行，起点 B[k,0]，每行有 wmma_n 个元素。
        wmma::load_matrix_sync(b_frag, B + static_cast<size_t>(k) * wmma_n, wmma_n);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C, c_frag, wmma_n, wmma::mem_row_major);
}

// 两个版本共用输入转换、CPU 对照和逐元素检查。V1 固定 K=16。
bool check_wmma_case(const char* name, const float* A, const float* B,
                     int K = wmma_k, bool use_v2 = false) {
    if (K <= 0 || K % wmma_k != 0 || (!use_v2 && K != wmma_k)) {
        fprintf(stderr, "Invalid WMMA input: K=%d\n", K);
        return false;
    }
    std::vector<half> h_A(static_cast<size_t>(wmma_m) * K);
    std::vector<half> h_B(static_cast<size_t>(K) * wmma_n);
    const size_t a_bytes = h_A.size() * sizeof(half);
    const size_t b_bytes = h_B.size() * sizeof(half);
    float reference[wmma_m * wmma_n], output[wmma_m * wmma_n];
    // 本文件的测试输入都能由 FP16 精确表示。
    for (size_t idx = 0; idx < h_A.size(); ++idx) h_A[idx] = __float2half(A[idx]);
    for (size_t idx = 0; idx < h_B.size(); ++idx) h_B[idx] = __float2half(B[idx]);
    matmul_cpu(A, B, reference, wmma_m, wmma_n, K);

    half *d_A = nullptr, *d_B = nullptr;
    float* d_C = nullptr;
    check_cuda(cudaMalloc(&d_A, a_bytes));
    check_cuda(cudaMalloc(&d_B, b_bytes));
    check_cuda(cudaMalloc(&d_C, sizeof(output)));
    check_cuda(cudaMemcpy(d_A, h_A.data(), a_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_B, h_B.data(), b_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_C, 0xff, sizeof(output)));  // NaN 标记未写回的位置。

    const int grid_size = 1;
    const int block_size = 32;
    if (use_v2) {
        matmul_gpu_wmma_v2<<<grid_size, block_size>>>(d_A, d_B, d_C, K);
    } else {
        matmul_gpu_wmma_v1<<<grid_size, block_size>>>(d_A, d_B, d_C);
    }
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(output, d_C, sizeof(output), cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(d_A));
    check_cuda(cudaFree(d_B));
    check_cuda(cudaFree(d_C));

    printf("WMMA %s %s: K=%d, MMA calls=%d, ", use_v2 ? "V2" : "V1", name, K, K / wmma_k);
    float max_error = 0.0f;
    for (int idx = 0; idx < wmma_m * wmma_n; ++idx) {
        if (!isfinite(output[idx])) {
            printf("non-finite C[%d,%d], FAIL\n", idx / wmma_n, idx % wmma_n);
            return false;
        }
        max_error = fmaxf(max_error, fabsf(output[idx] - reference[idx]));
    }
    bool passed = max_error <= 1e-4f;
    printf("C[0,0]=%.6f, expected=%.6f, max_error=%.3g, %s\n",
           output[0], reference[0], max_error, passed ? "PASS" : "FAIL");
    return passed;
}

bool check_wmma_v1() {
    float A[wmma_m * wmma_k], B[wmma_k * wmma_n];
    int passed = 0;
    // 单位矩阵 × 非对称矩阵，C 应等于 B，检查行列布局。
    for (int i = 0; i < wmma_m; ++i) {
        for (int k = 0; k < wmma_k; ++k) A[i * wmma_k + k] = (i == k) ? 1.0f : 0.0f;
    }
    for (int idx = 0; idx < wmma_k * wmma_n; ++idx) B[idx] = idx + 1;
    passed += check_wmma_case("identity", A, B);

    // 每个输出累加 16 个 1，结果应全部为 16。
    for (float& x : A) x = 1.0f;
    for (float& x : B) x = 1.0f;
    passed += check_wmma_case("all ones", A, B);

    // 两个非对称矩阵，覆盖正负数和小数，也能发现 A、B 顺序颠倒。
    for (int idx = 0; idx < wmma_m * wmma_k; ++idx) A[idx] = (idx % 11 - 5) / 4.0f;
    for (int idx = 0; idx < wmma_k * wmma_n; ++idx) B[idx] = (idx % 13 - 6) / 8.0f;
    passed += check_wmma_case("signed fractions", A, B);
    printf("WMMA V1: %d/3 cases passed\n", passed);
    return passed == 3;
}

bool check_wmma_v2() {
    const int k_sizes[] = {16, 32, 64, 128, 1024};
    const int case_count = sizeof(k_sizes) / sizeof(k_sizes[0]);
    int passed = 0;
    for (int K : k_sizes) {
        std::vector<float> A(wmma_m * K), B(K * wmma_n);
        // 子块之间取值不同，便于发现重复加载同一块或漏掉前面部分和的问题。
        for (int idx = 0; idx < wmma_m * K; ++idx) A[idx] = (idx % 11 - 5) / 4.0f;
        for (int idx = 0; idx < K * wmma_n; ++idx) B[idx] = (idx % 13 - 6) / 8.0f;
        passed += check_wmma_case("signed fractions", A.data(), B.data(), K, true);
    }
    printf("WMMA V2: %d/%d cases passed\n", passed, case_count);
    return passed == case_count;
}

int main() {
    bool v1_passed = check_wmma_v1();
    bool v2_passed = check_wmma_v2();
    return v1_passed && v2_passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
