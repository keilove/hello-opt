#include <iostream>
#include <cuda_runtime.h>

__global__ void add_kernel(float* A, float* B, float* C, int N){
	
	
	/*
	 idx为全局线程id
	 blockIdx.x  当前是第几个block
	 threadIdx.x 线程在‘当前block’的编号
	 blockDim.x 是一个block的thread数量
	 gridDim.x 是一个grid的block数量
	*/
	int idx = blockIdx.x * blockDim.x + threadIdx.x;

	//stride 总线程数 
	int stride = blockDim.x * gridDim.x;
	for (int i = idx; i<N; i += stride){
		C[i] = A[i] + B[i];
	}
}

int main(){
	int N = 1024;
	size_t size = N*sizeof(float);
	
	//host 内存
	float *h_A = new float[N];
	float *h_B = new float[N];
	float *h_C = new float[N];

	for (int i = 0; i < N; i++){
		h_A[i] = i;
		h_B[i] = 2 * i;	
	}

	//device 内存
	float *d_A, *d_B, *d_C;
	cudaMalloc(&d_A, size);
	cudaMalloc(&d_B,size);
	cudaMalloc(&d_C,size);

	//拷贝到GPU
	cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

	//Launch Kernel
	int blockSize = 256;
    int gridSize = (N + blockSize -1) / blockSize;   
	add_kernel<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);		//原始dispatch
	
	cudaDeviceSynchronize();
	
	//拷贝回CPU
	cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
	
	//验证结果
	for (int i = 0; i < N; i++){
		std::cout << h_A[i] << " + " << h_B[i] << " = " << h_C[i] << std::endl;

	}

	//释放
	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);
	
	delete[] h_A;
	delete[] h_B;
	delete[] h_C;

	return 0;

}
