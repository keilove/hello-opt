#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// CPU reference：对一行 N 个元素归一化，weight、bias 均有 N 个元素。
// 前提：N > 0，eps 为有限正数，输入和参数为有限值。
void layernorm_cpu(const float* input, const float* weight, const float* bias,
                   float* output, int N, float eps) {
    // 1. 求均值。reference 使用 double 累加，减少参考结果自身的误差。
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        sum += input[i];
    }
    double mean = sum / N;

    // 2. 中心化后再求平方和，避免 E[x*x]-E[x]*E[x] 的数值抵消。
    double centered_sum_square = 0.0;
    for (int i = 0; i < N; ++i) {
        double centered = static_cast<double>(input[i]) - mean;
        centered_sum_square += centered * centered;
    }
    // LayerNorm 使用除以 N 的方差，不是统计学无偏估计中的 N-1。
    double variance = centered_sum_square / N;
    double inv_std = 1.0 / sqrt(variance + eps);

    // 3. 减均值、乘标准差倒数，再逐位置缩放和平移。
    for (int i = 0; i < N; ++i) {
        double normalized = (static_cast<double>(input[i]) - mean) * inv_std;
        output[i] = static_cast<float>(normalized * weight[i] + bias[i]);
    }
}

// 期望值独立给出；任意 weight/bias 下，不要求输出均值为 0。
bool check_case(const char* name, const float* input, const float* weight,
                const float* bias, const float* expected, int N, float eps) {
    float* output = new float[N];
    layernorm_cpu(input, weight, bias, output, N, eps);
    bool passed = true;
    double max_error = 0.0;
    printf("%s (eps=%g)\n  output: ", name, eps);
    for (int i = 0; i < N; ++i) {
        printf("%.7f ", output[i]);
        double error = fabs(static_cast<double>(output[i]) - expected[i]);
        max_error = fmax(max_error, error);
        if (!isfinite(output[i]) || error > 1e-6 + 1e-6 * fabs(expected[i])) {
            passed = false;
        }
    }
    printf("\n  max_error=%.3g, %s\n", max_error, passed ? "PASS" : "FAIL");
    delete[] output;
    return passed;
}

#include <cuda_runtime.h>

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

// 完整 warp 求和，结果只保证在 lane 0 中有效。
__device__ float warp_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// 连续矩阵 [M,N]，每个 block 负责一行；weight、bias 为所有行共用的 N 个参数。
// 要求 M,N>0，有限输入/参数，eps>0，FP32 中间归约不溢出。
// block_size 必须为 32 的整数倍且不超过 1024。
__global__ void layernorm_gpu(const float* input, const float* weight,
                              const float* bias, float* output,
                              int M, int N, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int laneId = tid % warpSize;
    int warpId = tid / warpSize;
    int warpNum = blockDim.x / warpSize;
    size_t row_offset = static_cast<size_t>(row) * N;
    const float* row_input = input + row_offset;
    float* row_output = output + row_offset;
    int row_start = tid;
    int row_stride = blockDim.x;  // 当前行只由本 block 的线程合作处理。
    __shared__ float warp_sums[32];
    __shared__ float shared_mean;
    __shared__ float shared_inv_std;

    // 1. 每线程局部求和，再进行 warp/block 两级归约。
    float val = 0.0f;
    for (int i = row_start; i < N; i += row_stride) {
        val += row_input[i];
    }
    val = warp_sum(val);
    if (laneId == 0) warp_sums[warpId] = val;
    __syncthreads();
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_sums[laneId] : 0.0f;
        val = warp_sum(val);
        if (laneId == 0) shared_mean = val / N;
    }
    __syncthreads();  // 均值写好后，所有线程才能用它计算中心化平方。

    // 2. 再读输入，求中心化平方和，避免 E[x*x]-E[x]^2 的抵消。
    val = 0.0f;
    for (int i = row_start; i < N; i += row_stride) {
        float centered = row_input[i] - shared_mean;
        val += centered * centered;
    }
    val = warp_sum(val);
    if (laneId == 0) warp_sums[warpId] = val;
    __syncthreads();
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_sums[laneId] : 0.0f;
        val = warp_sum(val);
        if (laneId == 0) {
            shared_inv_std = rsqrtf(val / N + eps);
        }
    }
    __syncthreads();  // 标准差倒数供所有线程共同使用。

    // 3. 每个线程计算自己的输出；不需要跨 block 原子更新。
    for (int i = row_start; i < N; i += row_stride) {
        float normalized = (row_input[i] - shared_mean) * shared_inv_std;
        row_output[i] = normalized * weight[i] + bias[i];
    }
}

bool check_gpu_case(const char* name, const float* input, const float* weight,
                    const float* bias, int M, int N, float eps) {
    size_t count = static_cast<size_t>(M) * N;
    size_t bytes = count * sizeof(float);
    size_t parameter_bytes = static_cast<size_t>(N) * sizeof(float);
    float* reference = new float[count];
    float* output = new float[count];
    for (int row = 0; row < M; ++row) {
        size_t base = static_cast<size_t>(row) * N;
        layernorm_cpu(input + base, weight, bias, reference + base, N, eps);
    }
    float *d_input = nullptr, *d_weight = nullptr, *d_bias = nullptr, *d_output = nullptr;
    check_cuda(cudaMalloc(&d_input, bytes));
    check_cuda(cudaMalloc(&d_weight, parameter_bytes));
    check_cuda(cudaMalloc(&d_bias, parameter_bytes));
    check_cuda(cudaMalloc(&d_output, bytes));
    check_cuda(cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_weight, weight, parameter_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_bias, bias, parameter_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_output, 0xff, bytes));
    const int grid_size = M;
    const int block_size = 256;
    layernorm_gpu<<<grid_size, block_size>>>(d_input, d_weight, d_bias, d_output, M, N, eps);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost));

    bool passed = true;
    double max_error = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double error = fabs(static_cast<double>(output[i]) - reference[i]);
        if (!isfinite(output[i]) || error > 1e-5 + 1e-5 * fabs(reference[i])) {
            if (passed) fprintf(stderr, "%s mismatch at row=%zu col=%zu: GPU=%g CPU=%g\n",
                                name, i / N, i % N, output[i], reference[i]);
            passed = false;
        }
        max_error = fmax(max_error, error);
    }
    // 不要求任意 weight/bias 下输出均值为零或方差为一。
    printf("GPU %s: M=%d, N=%d, max_error=%.3g, %s\n",
           name, M, N, max_error, passed ? "PASS" : "FAIL");
    check_cuda(cudaFree(d_input));
    check_cuda(cudaFree(d_weight));
    check_cuda(cudaFree(d_bias));
    check_cuda(cudaFree(d_output));
    delete[] reference;
    delete[] output;
    return passed;
}
int main() {
    const float eps = 1e-5f;
    const float input[] = {1.0f, 2.0f, 3.0f};
    const float ones[] = {1.0f, 1.0f, 1.0f};
    const float zeros[] = {0.0f, 0.0f, 0.0f};
    // 均值=2，方差=2/3，eps=1e-5 时归一化结果如下。
    const float normalized[] = {-1.224735686f, 0.0f, 1.224735686f};
    const float constant[] = {5.0f, 5.0f, 5.0f};
    const float weights[] = {-2.0f, 0.0f, 0.5f};
    const float biases[] = {1.0f, -3.0f, 2.0f};
    const float affine_expected[] = {3.449471372f, -3.0f, 2.612367843f};

    // 大均值、小方差：平移输入不应改变理想归一化结果。
    const float shifted[] = {10000.0f, 10001.0f, 10002.0f};
    const float single[] = {7.0f};
    const float single_weight[] = {3.0f};
    const float single_bias[] = {-2.0f};
    const float single_expected[] = {-2.0f};

    // 显式检查 eps：均值=0、方差=1、eps=3，标准差倒数为 1/2。
    const float pair[] = {-1.0f, 1.0f};
    const float pair_expected[] = {-0.5f, 0.5f};

    int failures = 0;
    failures += !check_case("[1, 2, 3]", input, ones, zeros, normalized, 3, eps);
    failures += !check_case("constant input", constant, ones, zeros, zeros, 3, eps);
    failures += !check_case("constant input with bias", constant, weights, biases, biases, 3, eps);
    failures += !check_case("nonuniform weight and bias", input, weights, biases, affine_expected, 3, eps);
    failures += !check_case("large mean, small variance", shifted, ones, zeros, normalized, 3, eps);
    failures += !check_case("single element", single, single_weight, single_bias, single_expected, 1, eps);
    failures += !check_case("explicit eps effect", pair, ones, zeros, pair_expected, 2, 3.0f);
    printf("CPU LayerNorm: %d/7 cases passed\n", 7 - failures);
    int gpu_failures = 0;
    gpu_failures += !check_gpu_case("basic", input, ones, zeros, 1, 3, eps);
    gpu_failures += !check_gpu_case("constant", constant, ones, zeros, 1, 3, eps);
    gpu_failures += !check_gpu_case("constant with bias", constant, weights, biases, 1, 3, eps);
    gpu_failures += !check_gpu_case("nonuniform affine", input, weights, biases, 1, 3, eps);
    gpu_failures += !check_gpu_case("large mean, small variance", shifted, ones, zeros, 1, 3, eps);
    gpu_failures += !check_gpu_case("single", single, single_weight, single_bias, 1, 1, eps);
    gpu_failures += !check_gpu_case("explicit eps", pair, ones, zeros, 1, 2, 3.0f);

    const int shapes[][2] = {{1,31}, {1,32}, {1,33}, {1,255}, {1,256},
                             {7,257}, {32,4096}, {3,1}};
    for (const auto& shape : shapes) {
        int M = shape[0];
        int N = shape[1];
        float* matrix = new float[static_cast<size_t>(M) * N];
        float* matrix_weight = new float[N];
        float* matrix_bias = new float[N];
        for (int col = 0; col < N; ++col) {
            matrix_weight[col] = static_cast<float>(col % 7 - 3) * 0.25f;
            matrix_bias[col] = static_cast<float>(col % 5 - 2) * 0.125f;
        }
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < N; ++col) {
                matrix[static_cast<size_t>(row) * N + col] =
                    static_cast<float>((col * (row + 3) + row * 7) % 101 - 50) * 0.125f;
            }
        }
        gpu_failures += !check_gpu_case("boundary/multi-row", matrix, matrix_weight,
                                       matrix_bias, M, N, eps);
        delete[] matrix;
        delete[] matrix_weight;
        delete[] matrix_bias;
    }
    printf("GPU LayerNorm: %d/15 cases passed\n", 15 - gpu_failures);
    return failures == 0 && gpu_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}