/**
 * @file _version.cc
 * @brief Returns the version string of the onnx-light package.
 */

#include <string>

#include "../onnx_proto/cmake/onnx_light_version.h"

namespace onnx_light {

/**
 * Returns the package version string.
 *
 * @return Version string.
 */
const std::string &version() {
  static const std::string kVersion = ONNX_LIGHT_VERSION;
  return kVersion;
}

} // namespace onnx_light
