#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h> 

__global__ void reduce_sum(float* A, float* B, float* C, float* result, int N) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // 每个线程先在寄存器中累加自己的部分和。
    float val = 0.0f;
    for (int i = idx; i < N; i += stride) {
        val += A[i] + B[i] + C[i];
    }

    // 当前启动配置为 256 个线程，是 32 的整数倍。
    int warpId = threadIdx.x / warpSize;
    int laneId = threadIdx.x % warpSize;
    __shared__ float warp_sums[32];

    // 第一轮：每个 warp 内求和，lane 0 得到本 warp 的和。
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    if (laneId == 0) {
        warp_sums[warpId] = val;
    }

    // warp 0 接下来会读取其他 warp 的结果，必须同步整个 block。
    // 即使 idx >= N，线程也不能提前 return，仍须参与归约和同步。
    __syncthreads();

    // 第二轮：warp 0 合并各 warp 的部分和。
    if (warpId == 0) {
        int warpNum = blockDim.x / warpSize;
        val = (laneId < warpNum) ? warp_sums[laneId] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
        // 每个 block 只用一次原子加，合并到全局输出。
        // 保证对线程更新统一地址时，不会丢失更新
        if (laneId == 0) {
            atomicAdd(result, val);
        }
    }
}

int main(){

    int N = 1 << 20;
    float* h_A = new float[N];
    float* h_B = new float[N];
    float* h_C = new float[N];

    for (int i = 0; i < N; i++){
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
        h_C[i] = 3.0f;
    }

    float* h_result = (float*)malloc(1 * sizeof(float));

    
    float *d_A, *d_B, *d_C, *d_result;
    cudaMalloc(&d_A,N*sizeof(float));
    cudaMalloc(&d_B,N*sizeof(float));
    cudaMalloc(&d_C,N*sizeof(float));
    cudaMalloc(&d_result,1*sizeof(float));

    cudaMemcpy(d_A, h_A, N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, N*sizeof(float), cudaMemcpyHostToDevice);

    int block_size = 256;
    // int grid_size = (N + block_size - 1) / block_size;
    int grid_size = 256; 
    const int warmup_repeat = 50;
    const int repeat = 200;

    // 用函数检查错误，避免引入宏；计时失败时不继续报告性能。
    auto check = [](cudaError_t error) {
        if (error != cudaSuccess) {
            fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
            exit(EXIT_FAILURE);
        }
    };
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    // 预热：每轮重新清零，防止在上轮结果上继续累加。
    for (int r = 0; r < warmup_repeat; ++r) {
        check(cudaMemset(d_result, 0, sizeof(float)));
        reduce_sum<<<grid_size, block_size>>>(d_A, d_B, d_C, d_result, N);
        check(cudaGetLastError());
    }
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));

    // 正式计时包含“清零 + 归约”，不包含 H2D、D2H 和打印。
    // 同一默认 stream 中按顺序执行，循环内不额外同步。
    check(cudaEventRecord(start));
    for (int r = 0; r < repeat; ++r) {
        check(cudaMemset(d_result, 0, sizeof(float)));
        reduce_sum<<<grid_size, block_size>>>(d_A, d_B, d_C, d_result, N);
        check(cudaGetLastError());
    }
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    check(cudaEventElapsedTime(&total_ms, start, stop));
    printf("N = %d, block_size = %d, grid_size = %d\n", N, block_size, grid_size);
    printf("Total reset + reduction time (%d repeats): %.6f ms\n", repeat, total_ms);
    printf("Average reset + reduction time: %.6f ms\n", total_ms / repeat);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));

    check(cudaMemcpy(h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost));
    
    // 检查最后一轮：每个位置贡献 6，N=2^20 时预期为 6291456。
    float expected = 6.0f * N;
    bool passed = (*h_result == expected);
    printf("result = %f, expected = %f, %s\n",
           *h_result, expected, passed ? "PASS" : "FAIL");

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    free(h_result);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_result);

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}