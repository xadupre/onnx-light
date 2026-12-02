cmake_minimum_required(VERSION 4.0)
project(register_custom_cuda_kernel LANGUAGES CXX CUDA)

find_package(onnx_light CONFIG REQUIRED)

add_executable(register_custom_cuda_kernel main.cc cuda_abs.cu)
target_compile_features(register_custom_cuda_kernel PRIVATE cxx_std_20 cuda_std_17)
target_link_libraries(register_custom_cuda_kernel PRIVATE onnx_light::lib_onnx_kernels)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME register_custom_cuda_kernel COMMAND register_custom_cuda_kernel)
endif()
