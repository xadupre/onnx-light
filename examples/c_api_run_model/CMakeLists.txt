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

# onnx-light installs shared libraries by default. Windows has no rpath, so
# copy the DLLs next to the built binary to make it runnable in place.
if(WIN32)
  add_custom_command(TARGET c_api_run_model POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy -t $<TARGET_FILE_DIR:c_api_run_model>
            $<TARGET_RUNTIME_DLLS:c_api_run_model>
    COMMAND_EXPAND_LISTS)
endif()
