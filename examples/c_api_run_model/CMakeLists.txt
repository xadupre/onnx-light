# Standalone C client of the onnx-light C API.
#
# onnx_light must be installed with -DONNX_LIGHT_BUILD_C_API=ON (see build.sh),
# then this project is configured with CMAKE_PREFIX_PATH pointing at the install.
cmake_minimum_required(VERSION 4.0)
project(c_api_run_model LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(onnx_light REQUIRED)

add_executable(c_api_run_model main.c)
target_link_libraries(c_api_run_model PRIVATE onnx_light::lib_onnx_light_c)
if(NOT WIN32)
  target_link_libraries(c_api_run_model PRIVATE m)
endif()
