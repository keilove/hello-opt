#include <stdio.h>
#include <math.h>
#include <stdlib.h>

// CPU reference：处理一维数组；要求 N > 0，输入为有限浮点数。
// input 至少有 N 个元素，output 至少有 N 个可写元素。
void softmax_cpu(const float* input, float* output, int N) {
    // 第一步：求最大值。不能初始化为 0，否则不适合全负数输入。
    float max_val = input[0];
    for (int i = 1; i < N; ++i) {
        max_val = fmaxf(max_val, input[i]);
    }

    // 第二、三步：减最大值、取指数，同时累加分母。
    // 最大项的指数是 exp(0)=1，避免直接 exp(input[i]) 溢出。
    double sum_exp = 0.0;
    for (int i = 0; i < N; ++i) {
        output[i] = expf(input[i] - max_val);
        sum_exp += output[i];
    }

    // 第四步：每个指数值除以共同的分母。
    for (int i = 0; i < N; ++i) {
        output[i] = static_cast<float>(output[i] / sum_exp);
    }
}

// 独立给出期望值；同时检查非负、有限、总和近似为 1。
bool check_case(const char* name, const float* input,
                const float* expected, int N) {
    float* output = new float[N];
    softmax_cpu(input, output, N);
    const double tolerance = 1e-6;
    double sum = 0.0;
    bool passed = true;
    printf("%s\n  output: ", name);
    for (int i = 0; i < N; ++i) {
        printf("%.7f ", output[i]);
        sum += output[i];
        if (!isfinite(output[i]) || output[i] < 0.0f ||
            fabs(static_cast<double>(output[i]) - expected[i]) > tolerance) {
            passed = false;
        }
    }
    if (!isfinite(sum) || fabs(sum - 1.0) > tolerance) {
        passed = false;
    }
    printf("\n  sum: %.7f, %s\n", sum, passed ? "PASS" : "FAIL");
    delete[] output;
    return passed;
}

#include <cuda_runtime.h>
#include <math_constants.h>

// 检查 CUDA 调用，不使用宏，便于逐步阅读。
void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

// 完整 warp 的归约结果仅在 lane 0 中有效。
__device__ float warp_max(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__device__ float warp_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// 学习版本：一个 block 处理整个一维数组，固定 256 个线程。
// 支持 N > 0 的有限 float 输入；线程数必须为 32 的整数倍且不超过 1024。
__global__ void softmax_gpu(const float* input, float* output, int N) {
    int tid = threadIdx.x;  // block 内编号，用来计算 warpId 和 laneId。
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // 全局线程编号。
    int stride = blockDim.x * gridDim.x;  // 整个一维 grid 的线程数量。
    // 本算法要求 gridDim.x == 1，因此 idx == tid，stride == blockDim.x。
    // 显式保留完整公式；改为多个 block 仍需重新设计跨 block 归约。
    int laneId = tid % warpSize;
    int warpId = tid / warpSize;
    int warpNum = blockDim.x / warpSize;
    __shared__ float warp_values[32];
    __shared__ float shared_max;
    __shared__ float shared_sum;

    // 1. 线程先求自己负责的所有元素的最大值。
    // 未分到元素的线程持有负无穷，但仍参与所有同步点。
    float val = -CUDART_INF_F;
    for (int i = idx; i < N; i += stride) {
        val = fmaxf(val, input[i]);
    }
    val = warp_max(val);
    if (laneId == 0) warp_values[warpId] = val;
    __syncthreads();  // 等待所有 warp 写好部分最大值。

    // 2. warp 0 合并，线程 0 将 block 最大值写入 shared_max。
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_values[laneId] : -CUDART_INF_F;
        val = warp_max(val);
        if (laneId == 0) shared_max = val;
    }
    __syncthreads();  // 所有线程接下来都要读取 shared_max。

    // 3. 计算指数并暂存到 output，每线程累加部分指数和。
    val = 0.0f;
    for (int i = idx; i < N; i += stride) {
        float e = expf(input[i] - shared_max);
        output[i] = e;
        val += e;       // 每一个thread自己的和
    }
    val = warp_sum(val);    // 每个 warp 的部分和
    if (laneId == 0) warp_values[warpId] = val;
    __syncthreads();  // 复用共享数组，这次存放各 warp 的部分和。

    // 4. warp 0 合并指数和（整个block的），再将结果共享给整个 block。
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_values[laneId] : 0.0f;
        val = warp_sum(val);
        if (laneId == 0) shared_sum = val;
    }
    __syncthreads();

    // 5. 归一化；每个输出仍由原来计算它的线程负责。
    for (int i = idx; i < N; i += stride) {
        output[i] /= shared_sum;
    }
}

// 多行版本：连续行优先布局 [M, N]，每行独立做 softmax。
// 启动 grid_size=M；block_size 为 32 的整数倍且不超过 1024。
// 每个 block 有独立的共享内存，不需要跨 block 合并或原子操作。
__global__ void softmax_rows_gpu(const float* input, float* output, int M, int N) {
    int row = blockIdx.x;  // block 编号就是行号。
    if (row >= M) return;  // 同一 block 的线程一起返回，不会分歧进入同步。
    int tid = threadIdx.x;
    size_t row_offset = static_cast<size_t>(row) * N;
    const float* row_input = input + row_offset;
    float* row_output = output + row_offset;
    int row_start = tid;
    // 只有本 block 的线程合作覆盖这一行，不乘 gridDim.x。
    int row_stride = blockDim.x;
    int laneId = tid % warpSize;
    int warpId = tid / warpSize;
    int warpNum = blockDim.x / warpSize;
    __shared__ float warp_values[32];
    __shared__ float shared_max;
    __shared__ float shared_sum;

    // 1. 线程先求自己负责的所有元素的最大值。
    // 未分到元素的线程持有负无穷，但仍参与所有同步点。
    float val = -CUDART_INF_F;
    for (int i = row_start; i < N; i += row_stride) {
        val = fmaxf(val, row_input[i]);
    }
    val = warp_max(val);
    if (laneId == 0) warp_values[warpId] = val;
    __syncthreads();  // 等待所有 warp 写好部分最大值。

    // 2. warp 0 合并，线程 0 将 block 最大值写入 shared_max。
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_values[laneId] : -CUDART_INF_F;
        val = warp_max(val);
        if (laneId == 0) shared_max = val;
    }
    __syncthreads();  // 所有线程接下来都要读取 shared_max。

    // 3. 计算指数并暂存到 output，每线程累加部分指数和。
    val = 0.0f;
    for (int i = row_start; i < N; i += row_stride) {
        float e = expf(row_input[i] - shared_max);
        row_output[i] = e;
        val += e;       // 每一个thread自己的和
    }
    val = warp_sum(val);    // 每个 warp 的部分和
    if (laneId == 0) warp_values[warpId] = val;
    __syncthreads();  // 复用共享数组，这次存放各 warp 的部分和。

    // 4. warp 0 合并指数和（整个block的），再将结果共享给整个 block。
    if (warpId == 0) {
        val = (laneId < warpNum) ? warp_values[laneId] : 0.0f;
        val = warp_sum(val);
        if (laneId == 0) shared_sum = val;
    }
    __syncthreads();

    // 5. 归一化；每个输出仍由原来计算它的线程负责。
    for (int i = row_start; i < N; i += row_stride) {
        row_output[i] /= shared_sum;
    }
}

// GPU 与 CPU reference 对比，同时检查输出非负、有限、和接近 1。
bool check_gpu_case(const char* name, const float* input, int N) {
    float* reference = new float[N];
    float* output = new float[N];
    softmax_cpu(input, reference, N);
    size_t bytes = static_cast<size_t>(N) * sizeof(float);
    float *d_input = nullptr, *d_output = nullptr;
    check_cuda(cudaMalloc(&d_input, bytes));
    check_cuda(cudaMalloc(&d_output, bytes));
    check_cuda(cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice));
    // 用 NaN 填充，帮助发现遗漏的输出元素。
    check_cuda(cudaMemset(d_output, 0xff, bytes));
    const int grid_size = 1;     // 当前整个数组由一个 block 完成归约。
    const int block_size = 256;  // 线程数量必须是 warpSize 的整数倍。
    softmax_gpu<<<grid_size, block_size>>>(d_input, d_output, N);
    check_cuda(cudaGetLastError());
    // 默认 stream 的同步式 D2H 会等待前面的 kernel 完成。
    check_cuda(cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost));

    bool passed = true;
    double sum = 0.0;
    double max_error = 0.0;
    for (int i = 0; i < N; ++i) {
        double error = fabs(static_cast<double>(output[i]) - reference[i]);
        if (!isfinite(output[i]) || output[i] < 0.0f ||
            error > 1e-6 + 1e-5 * fabs(reference[i])) {
            if (passed) fprintf(stderr, "%s mismatch at %d: GPU=%g CPU=%g\n",
                                name, i, output[i], reference[i]);
            passed = false;
        }
        max_error = fmax(max_error, error);
        sum += output[i];
    }
    if (!isfinite(sum) || fabs(sum - 1.0) > 1e-5) passed = false;
    printf("GPU %s: N=%d, sum=%.7f, max_error=%.3g, %s\n",
           name, N, sum, max_error, passed ? "PASS" : "FAIL");
    check_cuda(cudaFree(d_input));
    check_cuda(cudaFree(d_output));
    delete[] reference;
    delete[] output;
    return passed;
}

// 多行测试：每行单独调用 CPU reference，并检查每行的和而非整矩阵的和。
bool check_gpu_rows_case(int M, int N) {
    size_t count = static_cast<size_t>(M) * N;
    size_t bytes = count * sizeof(float);
    float* input = new float[count];
    float* reference = new float[count];
    float* output = new float[count];
    for (int row = 0; row < M; ++row) {
        size_t base = static_cast<size_t>(row) * N;
        for (int col = 0; col < N; ++col) {
            // 各行有不同的分布，避免重复同一行掩盖地址偏移错误。
            input[base + col] = static_cast<float>((col * (row + 3) + row * 7) % 101 - 50) * 0.25f;
        }
    }
    if (M == 2 && N == 3) {
        input[0] = 1.0f; input[1] = 2.0f; input[2] = 3.0f;
        input[3] = 5.0f; input[4] = 5.0f; input[5] = 5.0f;
    }
    for (int row = 0; row < M; ++row) {
        size_t base = static_cast<size_t>(row) * N;
        softmax_cpu(input + base, reference + base, N);
    }

    float *d_input = nullptr, *d_output = nullptr;
    check_cuda(cudaMalloc(&d_input, bytes));
    check_cuda(cudaMalloc(&d_output, bytes));
    check_cuda(cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_output, 0xff, bytes));
    const int grid_size = M;
    const int block_size = 256;
    softmax_rows_gpu<<<grid_size, block_size>>>(d_input, d_output, M, N);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost));

    bool passed = true;
    double max_error = 0.0;
    double max_row_sum_error = 0.0;
    for (int row = 0; row < M; ++row) {
        double sum = 0.0;
        size_t base = static_cast<size_t>(row) * N;
        for (int col = 0; col < N; ++col) {
            size_t i = base + col;
            double error = fabs(static_cast<double>(output[i]) - reference[i]);
            if (!isfinite(output[i]) || output[i] < 0.0f ||
                error > 1e-6 + 1e-5 * fabs(reference[i])) {
                if (passed) fprintf(stderr, "Multi-row mismatch at row=%d col=%d: GPU=%g CPU=%g\n",
                                    row, col, output[i], reference[i]);
                passed = false;
            }
            max_error = fmax(max_error, error);
            sum += output[i];
        }
        if (!isfinite(sum) || fabs(sum - 1.0) > 1e-5) passed = false;
        max_row_sum_error = fmax(max_row_sum_error, fabs(sum - 1.0));
        if (M == 2 && N == 3) {
            printf("  row %d output: %.7f %.7f %.7f, sum=%.7f\n", row,
                   output[base], output[base + 1], output[base + 2], sum);
        }
    }
    printf("GPU multi-row: M=%d, N=%d, grid_size=%d, block_size=%d, "
           "max_error=%.3g, max_row_sum_error=%.3g, %s\n",
           M, N, grid_size, block_size, max_error, max_row_sum_error, passed ? "PASS" : "FAIL");
    check_cuda(cudaFree(d_input));
    check_cuda(cudaFree(d_output));
    delete[] input;
    delete[] reference;
    delete[] output;
    return passed;
}
int main() {
    // 1. 基础输入。
    const float input1[] = {1.0f, 2.0f, 3.0f};
    const float expected1[] = {0.09003057f, 0.24472847f, 0.66524096f};

    // 2. 所有值相等，输出是均匀分布。
    const float input2[] = {5.0f, 5.0f, 5.0f};
    const float expected2[] = {1.0f / 3, 1.0f / 3, 1.0f / 3};

    // 3. 整体加上同一常数后，softmax 应保持不变。
    const float input3[] = {1001.0f, 1002.0f, 1003.0f};

    // 额外覆盖全负数和单元素。
    const float input4[] = {-1002.0f, -1001.0f, -1000.0f};
    const float input5[] = {-5.0f};
    const float expected5[] = {1.0f};

    int failures = 0;
    failures += !check_case("[1, 2, 3]", input1, expected1, 3);
    failures += !check_case("[5, 5, 5]", input2, expected2, 3);
    failures += !check_case("[1001, 1002, 1003]", input3, expected1, 3);
    failures += !check_case("[-1002, -1001, -1000]", input4, expected1, 3);
    failures += !check_case("[-5]", input5, expected5, 1);
    printf("CPU softmax: %d/5 cases passed\n", 5 - failures);

    int gpu_failures = 0;
    gpu_failures += !check_gpu_case("[1, 2, 3]", input1, 3);
    gpu_failures += !check_gpu_case("equal values", input2, 3);
    gpu_failures += !check_gpu_case("large positive", input3, 3);
    gpu_failures += !check_gpu_case("negative values", input4, 3);
    gpu_failures += !check_gpu_case("single element", input5, 1);

    // 覆盖 warp/block 边界及 N > blockDim.x 的循环处理。
    const int sizes[] = {31, 32, 33, 255, 256, 257, 1025, 4096};
    for (int N : sizes) {
        float* input = new float[N];
        for (int i = 0; i < N; ++i) {
            input[i] = static_cast<float>((i * 17) % 101 - 50) * 0.25f;
        }
        gpu_failures += !check_gpu_case("boundary/multi-element per thread", input, N);
        delete[] input;
    }
    printf("GPU softmax: %d/13 cases passed\n", 13 - gpu_failures);
    int rows_failures = 0;
    rows_failures += !check_gpu_rows_case(2, 3);
    rows_failures += !check_gpu_rows_case(7, 257);
    rows_failures += !check_gpu_rows_case(32, 4096);
    rows_failures += !check_gpu_rows_case(3, 1);
    rows_failures += !check_gpu_rows_case(1, 33);
    printf("GPU multi-row softmax: %d/5 cases passed\n", 5 - rows_failures);
    return failures == 0 && gpu_failures == 0 && rows_failures == 0
        ? EXIT_SUCCESS : EXIT_FAILURE;
}