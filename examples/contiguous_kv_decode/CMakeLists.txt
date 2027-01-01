cmake_minimum_required(VERSION 4.0)
project(contiguous_kv_decode LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(onnx_light REQUIRED)

add_executable(contiguous_kv_decode main.cc)
target_link_libraries(contiguous_kv_decode PRIVATE onnx_light::lib_onnx_kernels)

# onnx-light installs shared libraries by default. Windows has no rpath, so
# copy the DLLs next to the built binary to make it runnable in place.
if(WIN32)
  add_custom_command(TARGET contiguous_kv_decode POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy -t $<TARGET_FILE_DIR:contiguous_kv_decode>
            $<TARGET_RUNTIME_DLLS:contiguous_kv_decode>
    COMMAND_EXPAND_LISTS)
endif()
