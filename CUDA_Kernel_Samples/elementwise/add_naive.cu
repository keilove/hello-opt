#include <cuda_runtime.h>  // CUDA 运行时 API：内存分配、拷贝、核函数启动等
#include <stdio.h>         // 标准输入输出：printf 等
#include <stdlib.h>        // exit、malloc 等

__global__ void add(float* A, float* B, float* C, float* D, int N){

    int idx = blockIdx.x*blockDim.x + threadIdx.x;  // 计算全局线程索引
    int stride = blockDim.x * gridDim.x;  // 计算总线程数

    for (int i = idx; i< N; i+= stride){
        D[i] = A[i] + B[i] + C[i];  
    }
}


int main(){

    int N = 1 << 24;
    float *h_A = new float[N];
	float *h_B = new float[N];
	float *h_C = new float[N];
    float *h_D = new float[N];

    size_t size = sizeof(float) * N;

    for (int i = 0; i < N; i++){
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
        h_C[i] = 3.0f;
    }

    

    float *d_A, *d_B, *d_C, *d_D;
	cudaMalloc(&d_A, size);
	cudaMalloc(&d_B,size);
	cudaMalloc(&d_C,size);
	cudaMalloc(&d_D, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice); 
    cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice);

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    const int warmup_repeat = 50;
    const int repeat = 200;
    cudaEvent_t start, stop;
    // 创建 Event
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 预热：先提交 50 次 kernel，再用 stop 等待它们全部完成。
    for (int r = 0; r < warmup_repeat; r++) {
      add<<<grid_size, block_size>>>(d_A, d_B, d_C, d_D, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    // 正式测量：复用已创建的 Event，重新 record 会更新记录位置。
    cudaEventRecord(start);
    for (int r = 0; r < repeat; r++) {
      add<<<grid_size, block_size>>>(d_A, d_B, d_C, d_D, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, start, stop);  // 计算时间差
    float avg_ms = total_ms / repeat;  // 计算平均时间
    printf("Total time: %f ms\n", total_ms);
    printf("Average time: %f ms\n", avg_ms);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaMemcpy(h_D, d_D, size, cudaMemcpyDeviceToHost);

    // printf("h_D: ");
    // for (int i = 0; i < N; i++) {
    //     printf("%f ", h_D[i]);
    // }
    // printf("\n");  
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_D);

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_D;

    return 0;
}
