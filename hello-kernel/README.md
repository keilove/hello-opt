###算子开发

##算子：算子是对张量（Tensor）进行某种确定性计算的函数封装，并作为计算图中的节点参与调度与优化。
#理解：在框架层，算子是一个调度单位。包括"输入Tensor、输出Tensor、kernel实现（CPU/GPU）、dispatch逻辑（根据device和dtype选择实现）"；在系统层，算子是性能优化边界。如"kernel launch、kernel fusion、调度"，所以算子的划分决定了性能上线

##执行模型：SIMD和SIMT
#SIMD:一条指令，处理多个数据（向量化）。在CPU和国产芯片上
#SIMT:多线程执行同一程序，每个线程有自己的数据和上下文（标量化）。GPU架构
#对比：SIMD需要写数据流/SIMD需要数据对齐/SIMD是一次算一个向量，SIMT是算的标量/SIMD需要配合ping-pongng，来达到计算和搬运隐藏

##GPU架构
划分如下：
SM:GPU的基本计算核心，负责执行Warp,Block被调度到SM上运行，一个SM上可以运行多个Block
Grid:一次kernel launch中所有Block的集合
Block:一组可以协作的线程，看共享内存和同步
Warp:32个线程组成的最小执行单元。warp内所有线程必须执行同一条命令-->需要减少分支跳转。,thread有warp为单位执行
Thread:最小编程单位，每个线程处理一个数据。会被warp打包执行

#总结：Thread 是编程单位，Block 是协作单位，Grid 是调度范围，而 Warp 才是 GPU 真正执行的基本单位（在 SM 上以 SIMD 方式运行）


warp shuffle:允许同一个线程束进行数据交换
kernel启动后，gird里每一个block都会执行一份kernel代码

#开发步骤
mkdir build 
cmake ..
make
./add
