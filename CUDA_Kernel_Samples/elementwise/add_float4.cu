#include <cuda_runtime.h>  
#include <stdio.h>         
#include <stdlib.h>       
#include <math.h>
#include <limits.h>

// 检查 CUDA API 和 kernel 执行错误，避免失败后仍输出看似正常的计时。
#define CUDA_CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// N 始终是 float 元素总数，不是 float4 的组数。
// A/B/C/D 来自 cudaMalloc 起始地址，满足 float4 的 16 字节对齐要求。
__global__ void add_float4(const float* A, const float* B, const float* C, float* D, int N){

    int idx = blockIdx.x*blockDim.x + threadIdx.x;  
    int stride = blockDim.x * gridDim.x;  

    int group_count = N / 4;  // 只统计完整的四元素组。
    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    const float4* C4 = reinterpret_cast<const float4*>(C);
    float4* D4 = reinterpret_cast<float4*>(D);

    for (int i = idx; i < group_count; i += stride){
        // A4[i] 对应 A[4*i] 到 A[4*i+3]，转换指针不复制数据。
        float4 a = A4[i];
        float4 b = B4[i];
        float4 c = C4[i];
        D4[i] = make_float4(a.x + b.x + c.x,
                           a.y + b.y + c.y,
                           a.z + b.z + c.z,
                           a.w + b.w + c.w);
    }

    // 尾部最多三个 float：交给最前面的几个线程，避免 float4 越界。
    int tail = group_count * 4;
    if (idx < N - tail) {
        int i = tail + idx;
        D[i] = A[i] + B[i] + C[i];
    }
}

int main(int argc, char** argv){
    // 默认使用大数组测性能，也可运行 ./add_float4 7 检查尾部。
    long requested_N = 1 << 24;
    if (argc > 2) {
        fprintf(stderr, "Usage: %s [N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2) {
        char* end = nullptr;
        requested_N = strtol(argv[1], &end, 10);
        // 保证 ceil(N/4) 和 grid-stride 索引计算不会溢出 int。
        if (end == argv[1] || *end != '\0' || requested_N <= 0 || requested_N > INT_MAX - 1024) {
            fprintf(stderr, "N must be an integer in [1, %d]\n", INT_MAX - 1024);
            return EXIT_FAILURE;
        }
    }
    const int N = static_cast<int>(requested_N);
    const size_t size = sizeof(float) * static_cast<size_t>(N);
    float* h_A = new float[N];
    float* h_B = new float[N];
    float* h_C = new float[N];
    float* h_D = new float[N];

    for (int i = 0; i < N; ++i) {
        // 用不同位置的精确二进制小数，帮助发现分量顺序或索引写错。
        h_A[i] = static_cast<float>(i % 17) * 0.25f;
        h_B[i] = static_cast<float>(i % 7) * -0.5f;
        h_C[i] = 3.0f;
    }

    float *d_A, *d_B, *d_C, *d_D;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));
    CUDA_CHECK(cudaMalloc(&d_D, size));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice));

    const int block_size = 256;
    const int group_count = (N + 3) / 4;  // 向上取整，为尾部也保留线程。
    const int grid_size = (group_count + block_size - 1) / block_size;
    const int warmup_repeat = 50;
    const int repeat = 200;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 先单独运行并验证，计时只针对已经检查过的计算。
    CUDA_CHECK(cudaMemset(d_D, 0xff, size));  // 未写入的位置保留为 NaN。
    add_float4<<<grid_size, block_size>>>(d_A, d_B, d_C, d_D, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_D, d_D, size, cudaMemcpyDeviceToHost));
    bool passed = true;
    for (int i = 0; i < N; ++i) {
        float expected = h_A[i] + h_B[i] + h_C[i];
        if (!isfinite(h_D[i]) || fabsf(h_D[i] - expected) > 1e-6f) {
            fprintf(stderr, "Mismatch at %d: expected %f, got %f\n", i, expected, h_D[i]);
            passed = false;
            break;
        }
    }

    if (passed) {
        for (int r = 0; r < warmup_repeat; ++r) {
            add_float4<<<grid_size, block_size>>>(d_A, d_B, d_C, d_D, N);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        // 复用同一对 Event，H2D/D2H 和检查都在计时区间外。
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < repeat; ++r) {
            add_float4<<<grid_size, block_size>>>(d_A, d_B, d_C, d_D, N);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(stop));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        float avg_ms = total_ms / repeat;
        double bandwidth_gbs = static_cast<double>(N) * 16 / (avg_ms * 1e6);
        printf("PASS: N=%d, block_size=%d, grid_size=%d\n", N, block_size, grid_size);
        printf("Total time: %.6f ms\nAverage time: %.6f ms\n", total_ms, avg_ms);
        printf("Logical effective bandwidth: %.2f GB/s\n", bandwidth_gbs);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_D));
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_D;

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

