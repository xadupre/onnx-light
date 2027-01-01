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

# onnx-light installs shared libraries by default. Windows has no rpath, so
# copy the DLLs next to the built binary to make it runnable in place.
if(WIN32)
  add_custom_command(TARGET register_custom_cuda_kernel POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy -t $<TARGET_FILE_DIR:register_custom_cuda_kernel>
            $<TARGET_RUNTIME_DLLS:register_custom_cuda_kernel>
    COMMAND_EXPAND_LISTS)
endif()
