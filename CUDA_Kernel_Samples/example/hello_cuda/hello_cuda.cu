#include <stdio.h>

__global__ void hello_from_gpu() {
    printf("Hello World from the GPU\n");
    printf("Block: %d, Thread: %d\n", blockIdx.x, threadIdx.x);
    printf("Block Dim: %d\n", blockDim.x);
    printf("全局线程索引: %d\n", blockIdx.x * blockDim.x + threadIdx.x);
    printf("线程总数: %d\n", gridDim.x * blockDim.x);
}

int main() {
    hello_from_gpu<<<2, 2>>>();
    cudaDeviceSynchronize();  // 同步，CPU等待GPU完成任务
    return 0;
}