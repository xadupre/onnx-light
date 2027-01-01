cmake_minimum_required(VERSION 4.0)
project(parallel_for_profiling LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(onnx_light REQUIRED)

add_executable(parallel_for_profiling main.cc)
target_link_libraries(parallel_for_profiling PRIVATE onnx_light::lib_onnx_kernels)

# onnx-light installs shared libraries by default. Windows has no rpath, so
# copy the DLLs next to the built binary to make it runnable in place.
if(WIN32)
  add_custom_command(TARGET parallel_for_profiling POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy -t $<TARGET_FILE_DIR:parallel_for_profiling>
            $<TARGET_RUNTIME_DLLS:parallel_for_profiling>
    COMMAND_EXPAND_LISTS)
endif()
