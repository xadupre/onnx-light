cmake_minimum_required(VERSION 4.0)
project(calibration_profile_backend LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(onnx_light REQUIRED)

add_executable(calibration_profile_backend main.cc)
target_link_libraries(calibration_profile_backend PRIVATE onnx_light::lib_onnx_core)

# onnx-light installs shared libraries by default. Windows has no rpath, so
# copy the DLLs next to the built binary to make it runnable in place.
if(WIN32)
  add_custom_command(TARGET calibration_profile_backend POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy -t $<TARGET_FILE_DIR:calibration_profile_backend>
            $<TARGET_RUNTIME_DLLS:calibration_profile_backend>
    COMMAND_EXPAND_LISTS)
endif()
