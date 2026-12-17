#include <cuda_runtime.h>  // CUDA 运行时 API：内存分配、拷贝、核函数启动等
#include <stdio.h>         // 标准输入输出：printf 等
#include <stdlib.h>        // exit、malloc 等

// 将标量 float 的左值 reinterpret 为 float4 引用，便于一次读写 4 个 float（向量化访存）
#define FLOAT4(a) *(float4*)(&(a))
// 整数上取整除法：ceil(a/b)，用于根据元素个数推算需要的线程块数等
#define CEIL(a,b) ((a+b-1)/(b))
// 包装 CUDA 调用：出错时打印文件、行号与错误信息并退出
#define cudaCheck(err) _cudaCheck(err, __FILE__, __LINE__)
void _cudaCheck(cudaError_t error, const char *file, int line) {
    if (error != cudaSuccess) {  // 若返回值不是成功
        printf("[CUDA ERROR] at file %s(line %d):\n%s\n", file, line, cudaGetErrorString(error));  // 打印位置与可读错误串
        exit(EXIT_FAILURE);  // 非零退出，避免在错误状态下继续执行
    }
    return;  // 成功则直接返回
};


// GPU 核函数：对长度为 N 的 float 数组做逐元素加法；每个线程一次处理 4 个 float（float4）
__global__ void elementwise_add_float4(float* a, float* b, float* c, int N) {
    // 全局线程一维索引对应的数据起始下标（每个线程负责 4 个连续 float，故乘 4）
    int idx = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if (idx >= N) return;  // 若起始下标已超出范围则该线程不工作（注意：N 非 4 的倍数时末线程可能仍越界，需更细边界处理才严谨）
    
    float4 tmp_a = FLOAT4(a[idx]);  // 从显存一次读入 a 的 4 个 float
    float4 tmp_b = FLOAT4(b[idx]);  // 同上，读入 b
    float4 tmp_c;                   // 存放结果向量
    tmp_c.x = tmp_a.x + tmp_b.x;    // 第 1 个分量相加
    tmp_c.y = tmp_a.y + tmp_b.y;    // 第 2 个分量相加
    tmp_c.z = tmp_a.z + tmp_b.z;    // 第 3 个分量相加
    tmp_c.w = tmp_a.w + tmp_b.w;    // 第 4 个分量相加
    FLOAT4(c[idx]) = tmp_c;         // 将 4 个结果一次写回 c
}

int main() {
    constexpr int N = 7;  // 向量长度（示例用小数组；并非常见 4 的倍数，与核函数边界需留意）
    float* a_h = (float*)malloc(N * sizeof(float));  // 在主机上为 a 分配堆内存
    float* b_h = (float*)malloc(N * sizeof(float));  // 主机上的 b
    float* c_h = (float*)malloc(N * sizeof(float));  // 主机上的结果 c
    for (int i = 0; i < N; i++) {
        a_h[i] = i;           // 初始化 a：0,1,2,...
        b_h[i] = N-1-i;       // 初始化 b：与 a 对称，便于手算核对和
    }

    float* a_d = nullptr;  // 设备端指针，初始为空
    float* b_d = nullptr;
    float* c_d = nullptr;
    cudaCheck(cudaMalloc((void**)&a_d, N * sizeof(float)));  // 在 GPU 上分配 a 的空间
    cudaCheck(cudaMalloc((void**)&b_d, N * sizeof(float)));  // 分配 b
    cudaCheck(cudaMalloc((void**)&c_d, N * sizeof(float)));  // 分配 c
    cudaCheck(cudaMemcpy(a_d, a_h, N * sizeof(float), cudaMemcpyHostToDevice));  // 把 a 从 CPU 拷到 GPU
    cudaCheck(cudaMemcpy(b_d, b_h, N * sizeof(float), cudaMemcpyHostToDevice));  // 把 b 从 CPU 拷到 GPU

    int block_size = 1024;  // 每个线程块的线程数（一维）
    // 先按每线程 4 个元素算“逻辑线程数”= ceil(N/4)，再算网格维度 grid = ceil(该值/1024)
    int grid_size = CEIL(CEIL(N,4), 1024);
    elementwise_add_float4<<<grid_size, block_size>>>(a_d, b_d, c_d, N);  // 启动核函数：<<<网格维度, 块维度>>>

    cudaCheck(cudaMemcpy(c_h, c_d, N * sizeof(float), cudaMemcpyDeviceToHost));  // 把结果从 GPU 拷回主机
    printf("a_h:\n");  // 打印标题
    for (int i = 0; i < N; i++ ) {
        if (i == N-1) printf("%f\n", a_h[i]);  // 最后一个元素后换行
        else printf("%f ", a_h[i]);            // 其余元素后空格
    }
    printf("b_h:\n");
    for (int i = 0; i < N; i++ ) {
        if (i == N-1) printf("%f\n", b_h[i]);
        else printf("%f ", b_h[i]);
    }
    printf("c_h:\n");
    for (int i = 0; i < N; i++ ) {
        if (i == N-1) printf("%f\n", c_h[i]);
        else printf("%f ", c_h[i]);
    }
    return 0;  // 向操作系统报告正常结束（未释放 malloc/cudaMalloc，示例代码可后续补 free/cudaFree）
}
