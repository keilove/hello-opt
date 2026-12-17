#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// CPU reference：一行 N 个 float，weight 同样有 N 个元素。
// 要求 N > 0、eps 为有限正数、输入与权重均为有限值。
void rmsnorm_cpu(const float* input, const float* weight,
                 float* output, int N, float eps) {
    // 1. 求平方和。CPU reference 用 double 累加，减小参考值的误差。
    double sum_square = 0.0;
    for (int i = 0; i < N; ++i) {
        double x = input[i];
        sum_square += x * x;
    }

    // 2. 求平方均值，加 eps 后计算均方根的倒数。
    double mean_square = sum_square / N;
    double inv_rms = 1.0 / sqrt(mean_square + eps);

    // 3. 各元素乘共同的倒数，再乘自己对应的权重。
    for (int i = 0; i < N; ++i) {
        output[i] = static_cast<float>(input[i] * inv_rms * weight[i]);
    }
}

// 期望值独立给出，不用待测函数生成期望值。
bool check_case(const char* name, const float* input, const float* weight,
                const float* expected, int N, float eps) {
    float* output = new float[N];
    rmsnorm_cpu(input, weight, output, N, eps);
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

// 完整 warp 的 32 个 lane 都参与，最终 lane 0 持有总和。
__device__ float warp_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// input/output 为连续矩阵 [M,N]，weight 为长度 N 的向量，所有行共用。
// grid_size=M，一行一个 block；block_size 必须是 32 的整数倍且 <=1024。
// 学习版本使用 FP32 归约，假设输入平方和不溢出、eps 为有限正数。
__global__ void rmsnorm_gpu(const float* input, const float* weight,
                            float* output, int M, int N, float eps) {
    int row = blockIdx.x;
    if (row >= M) return;  // 同一 block 的所有线程一起返回。
    int tid = threadIdx.x;
    int laneId = tid % warpSize;
    int warpId = tid / warpSize;
    int warpNum = blockDim.x / warpSize;
    size_t row_offset = static_cast<size_t>(row) * N;
    const float* row_input = input + row_offset;
    float* row_output = output + row_offset;
    int row_start = tid;
    int row_stride = blockDim.x;  // 本 block 的线程共同覆盖本行，不乘 gridDim.x。
    __shared__ float warp_sums[32];
    __shared__ float shared_inv_rms;

    // 1. 每个线程在寄存器中累加自己负责的元素的平方。
    float val = 0.0f;
    for (int i = row_start; i < N; i += row_stride) {
        float x = row_input[i];
        val += x * x;
    }

    // 2. warp 内求和，lane 0 写入本 warp 的部分平方和。
    val = warp_sum(val);
    if (laneId == 0) warp_sums[warpId] = val;
    __syncthreads();  // warp 0 接下来要读取其他 warp 的结果。

    // 3. warp 0 合并整个 block 的平方和，由线程 0 计算归一化系数。
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_sums[laneId] : 0.0f;
        val = warp_sum(val);
        if (laneId == 0) {
            // rsqrtf(z) 计算 1/sqrt(z)，不是 sqrt(z)。
            shared_inv_rms = rsqrtf(val / N + eps);
        }
    }
    __syncthreads();  // 所有线程必须等待系数写好，才能读取。

    // 4. 输出：输入 × 本行均方根倒数 × 该列的权重。
    for (int i = row_start; i < N; i += row_stride) {
        row_output[i] = row_input[i] * shared_inv_rms * weight[i];
    }
}

bool check_gpu_case(const char* name, const float* input, const float* weight,
                    int M, int N, float eps) {
    size_t count = static_cast<size_t>(M) * N;
    size_t bytes = count * sizeof(float);
    size_t weight_bytes = static_cast<size_t>(N) * sizeof(float);
    float* reference = new float[count];
    float* output = new float[count];
    for (int row = 0; row < M; ++row) {
        size_t base = static_cast<size_t>(row) * N;
        rmsnorm_cpu(input + base, weight, reference + base, N, eps);
    }

    float *d_input = nullptr, *d_weight = nullptr, *d_output = nullptr;
    check_cuda(cudaMalloc(&d_input, bytes));
    check_cuda(cudaMalloc(&d_weight, weight_bytes));
    check_cuda(cudaMalloc(&d_output, bytes));
    check_cuda(cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_weight, weight, weight_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_output, 0xff, bytes));  // NaN 填充，发现漏写的输出。
    const int grid_size = M;
    const int block_size = 256;
    rmsnorm_gpu<<<grid_size, block_size>>>(d_input, d_weight, d_output, M, N, eps);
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
    // RMSNorm 输出可以为负，不要求元素之和为 1。
    printf("GPU %s: M=%d, N=%d, max_error=%.3g, %s\n",
           name, M, N, max_error, passed ? "PASS" : "FAIL");
    check_cuda(cudaFree(d_input));
    check_cuda(cudaFree(d_weight));
    check_cuda(cudaFree(d_output));
    delete[] reference;
    delete[] output;
    return passed;
}
int main() {
    const float eps = 1e-5f;
    const float input1[] = {3.0f, 4.0f};
    const float ones[] = {1.0f, 1.0f};
    // sqrt((9+16)/2 + 1e-5)，再分别用 3 和 4 除以它。
    const float expected1[] = {0.8485277980f, 1.1313703974f};

    const float zeros[] = {0.0f, 0.0f};
    const float weights[] = {2.0f, -0.5f};
    const float expected_zero[] = {0.0f, 0.0f};

    // 检查权重逐元素缩放，不是全行共用一个权重。
    const float expected_weighted[] = {1.6970555960f, -0.5656851987f};

    // 负输入应保留符号，不能套用 softmax 的非负约束。
    const float negative[] = {-3.0f, 4.0f};
    const float expected_negative[] = {-0.8485277980f, 1.1313703974f};

    // 单元素：2/sqrt(4+eps)，再乘 3，结果略小于 3。
    const float single[] = {2.0f};
    const float single_weight[] = {3.0f};
    const float expected_single[] = {2.9999962500f};

    // 明显的 eps 影响：均方值为 1，eps=3，倒数为 1/2。
    const float small[] = {1.0f, -1.0f};
    const float expected_eps[] = {0.5f, -0.5f};

    int failures = 0;
    failures += !check_case("[3, 4], unit weights", input1, ones, expected1, 2, eps);
    failures += !check_case("zero input", zeros, weights, expected_zero, 2, eps);
    failures += !check_case("nonuniform weights", input1, weights, expected_weighted, 2, eps);
    failures += !check_case("negative input", negative, ones, expected_negative, 2, eps);
    failures += !check_case("single element", single, single_weight, expected_single, 1, eps);
    failures += !check_case("explicit eps effect", small, ones, expected_eps, 2, 3.0f);
    printf("CPU RMSNorm: %d/6 cases passed\n", 6 - failures);
    int gpu_failures = 0;
    gpu_failures += !check_gpu_case("unit weights", input1, ones, 1, 2, eps);
    gpu_failures += !check_gpu_case("zero input", zeros, weights, 1, 2, eps);
    gpu_failures += !check_gpu_case("nonuniform weights", input1, weights, 1, 2, eps);
    gpu_failures += !check_gpu_case("negative input", negative, ones, 1, 2, eps);
    gpu_failures += !check_gpu_case("single element", single, single_weight, 1, 1, eps);
    gpu_failures += !check_gpu_case("explicit eps effect", small, ones, 1, 2, 3.0f);

    // warp/block 边界、多行，以及每线程处理多个元素。
    const int shapes[][2] = {{1,31}, {1,32}, {1,33}, {1,255}, {1,256},
                             {7,257}, {32,4096}, {3,1}};
    for (const auto& shape : shapes) {
        int M = shape[0];
        int N = shape[1];
        float* input = new float[static_cast<size_t>(M) * N];
        float* weight = new float[N];
        for (int col = 0; col < N; ++col) {
            weight[col] = static_cast<float>(col % 7 - 3) * 0.25f;
        }
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < N; ++col) {
                input[static_cast<size_t>(row) * N + col] =
                    static_cast<float>((col * (row + 3) + row * 7) % 101 - 50) * 0.125f;
            }
        }
        gpu_failures += !check_gpu_case("boundary/multi-row", input, weight, M, N, eps);
        delete[] input;
        delete[] weight;
    }
    printf("GPU RMSNorm: %d/14 cases passed\n", 14 - gpu_failures);
    return failures == 0 && gpu_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}