cmake_minimum_required(VERSION 3.18)
project(sgemm_op LANGUAGES CUDA CXX)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

add_executable(sgemm_op sgemm_op.cu)
add_executable(sgemm_op_wmma sgemm_op_wmma.cu)
