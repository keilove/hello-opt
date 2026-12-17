cmake_minimum_required(VERSION 3.18)
project(reduce_sum_op CUDA CXX)

set(CMAKE_CUDA_STANDARD 14)

# 很关键：指定你的 GPU 架构（3060 = sm_86）
set(CMAKE_CUDA_ARCHITECTURES 86)

add_executable(reduce_sum_op reduce_sum_op.cu)
