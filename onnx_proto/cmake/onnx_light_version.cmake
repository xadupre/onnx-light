set(_onnx_light_version_file "${CMAKE_CURRENT_LIST_DIR}/onnx_light_version.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_onnx_light_version_file}")
file(STRINGS "${_onnx_light_version_file}" _onnx_light_version_definitions
    REGEX "^#define ONNX_LIGHT_VERSION ")
list(LENGTH _onnx_light_version_definitions _onnx_light_version_count)
if(NOT _onnx_light_version_count EQUAL 1)
  message(FATAL_ERROR "Expected one ONNX_LIGHT_VERSION definition in ${_onnx_light_version_file}")
endif()
list(GET _onnx_light_version_definitions 0 _onnx_light_version_definition)
if(NOT _onnx_light_version_definition MATCHES
    "^#define ONNX_LIGHT_VERSION \"([0-9]+\\.[0-9]+\\.[0-9]+(\\.[0-9]+)?)\"$")
  message(FATAL_ERROR "Invalid ONNX_LIGHT_VERSION in ${_onnx_light_version_file}")
endif()
set(ONNX_LIGHT_VERSION "${CMAKE_MATCH_1}")
