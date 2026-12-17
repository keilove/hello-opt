#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h> 

__global__ void reduce_sum(float* A, float* B, float* C, float* D, int N){

   int idx = blockIdx.x*blockDim.x + threadIdx.x;  // 计算全局线程索引
   int stride = blockDim.x * gridDim.x;  // 计算总线程数
   for(int i = idx; i < N; i += stride){
       D[i] = A[i] + B[i] + C[i];  
   }

}


int main(){
    int N = 100;
    float* h_A = new float[N];
    float* h_B = new float[N];
    float* h_C = new float[N];
    float* h_D = new float[N];

    for (int i=0; i<N; i++){
        h_A[i] = 1.0f;
        h_B[i] = 1.0f;
        h_C[i] = 1.0f;
    }

    size_t size = sizeof(float) * N;
    float *d_A, *d_B, *d_C, *d_D;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_D, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice);

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    reduce_sum<<<grid_size, block_size>>>(d_A, d_B, d_C, d_D, N);

    cudaDeviceSynchronize();

    cudaMemcpy(h_D, d_D, size, cudaMemcpyDeviceToHost);

    float sum = 0;
    for (int i=0; i<N; i++){
        // printf("h_D[%d] = %f\n", i, h_D[i]);
        sum += h_D[i];
    }
    printf("Sum: %f\n", sum);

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