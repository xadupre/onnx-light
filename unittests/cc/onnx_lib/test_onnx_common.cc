#include "../common/array_ref.h"
#include "../common/assertions.h"
#include "../common/common.h"
#include "../common/constants.h"
#include "../common/file_utils.h"
#include "../common/path.h"
#include "../common/platform_helpers.h"
#include "../common/proto_util.h"
#include "../common/scoped_resource.h"
#include "../common/status.h"
#include "../common/tensor.h"
#include "onnx.h"
#include "onnx_lib/defs/controlflow/utils.h"
#include "onnx_lib/defs/math/utils.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

using namespace ONNX_LIGHT_NAMESPACE;

TEST(onnx_common, BoundedStringViews) {
  const char domain[] = {'a', 'i', '.', 'o', 'n', 'n', 'x', '!'};
  const std::string_view domain_view(domain, 7);
  EXPECT_TRUE(IsOnnxDomain(domain_view));
  EXPECT_EQ(NormalizeDomain(domain_view), "");
  EXPECT_FALSE(IsOnnxDomain(std::string_view(domain, sizeof(domain))));
  const char path[] = {'f', 'o', 'o', '!'};
  EXPECT_EQ(path_to_utf8(utf8_to_path(std::string_view(path, 3))), "foo");
  EXPECT_EQ(NormalizeDomain(std::string_view(path, 3)), "foo");
  const char operation[] = {'A', 'd', 'd', '!'};
  EXPECT_EQ(defs::math::utils::MathOpTwoIntegers(std::string_view(operation, 3), 2, 3), 5);
  EXPECT_THROW(
      defs::math::utils::MathOpTwoIntegers(std::string_view(operation, sizeof(operation)), 2, 3),
      InferenceError);
  EXPECT_EQ(handle_negative_axis_validate(std::string_view(path, 3), -1, 3), 2);
  EXPECT_THROW(handle_negative_axis_validate(std::string_view(path, 3), 3, 3), InferenceError);
}

namespace {

int &CloseCounter() {
  static int value = 0;
  return value;
}

void CountClose(int value) { CloseCounter() += value; }

struct CountCloseTraits {
  using type = int;
  static constexpr int invalid() { return -1; }
  static void close(int value) { CountClose(value); }
};

} // namespace

TEST(onnx_common, NamespaceAliases) {
  EXPECT_TRUE((
      std::is_same<ONNX_LIGHT_NAMESPACE::assert_error, ONNX_LIGHT_NAMESPACE::assert_error>::value));
  EXPECT_TRUE((std::is_same<ONNX_LIGHT_NAMESPACE::Common::Status,
                            ONNX_LIGHT_NAMESPACE::Common::Status>::value));
}

TEST(onnx_common, ArrayRefBasics) {
  const std::array<int, 2> expected_slice{2, 3};
  std::vector<int> values{1, 2, 3, 4};
  ONNX_LIGHT_NAMESPACE::ArrayRef<int> ref(values);
  EXPECT_EQ(ref.size(), 4);
  EXPECT_EQ(ref.front(), 1);
  EXPECT_EQ(ref.back(), 4);
  EXPECT_TRUE(ref.slice(1, 2).equals(ONNX_LIGHT_NAMESPACE::ArrayRef<int>(expected_slice)));
  EXPECT_EQ(ref.vec(), values);
}

TEST(onnx_common, CommonThrowAndConstants) {
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::NormalizeDomain(ONNX_LIGHT_NAMESPACE::AI_ONNX_DOMAIN),
            std::string(ONNX_LIGHT_NAMESPACE::ONNX_DOMAIN));
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::NormalizeDomain("custom.domain"), "custom.domain");
  EXPECT_TRUE(ONNX_LIGHT_NAMESPACE::IsOnnxDomain(ONNX_LIGHT_NAMESPACE::ONNX_DOMAIN));
  EXPECT_TRUE(ONNX_LIGHT_NAMESPACE::IsOnnxDomain(ONNX_LIGHT_NAMESPACE::AI_ONNX_DOMAIN));
  EXPECT_THROW(ONNX_THROW("common-", 4), std::runtime_error);
}

TEST(onnx_common, AssertionsAndStatus) {
  EXPECT_THROW(ONNX_ASSERT(false), ONNX_LIGHT_NAMESPACE::assert_error);

  try {
    ONNX_ASSERTM(false, "value=", 5);
    FAIL() << "Expected assert_error";
  } catch (const ONNX_LIGHT_NAMESPACE::assert_error &e) {
    EXPECT_NE(std::string(e.what()).find("value=5"), std::string::npos);
  }

  EXPECT_THROW(TENSOR_ASSERTM(false, "tensor"), ONNX_LIGHT_NAMESPACE::tensor_error);

  const auto &ok = ONNX_LIGHT_NAMESPACE::Common::Status::OK();
  EXPECT_TRUE(ok.IsOK());
  EXPECT_EQ(ok.ToString(), "OK");

  ONNX_LIGHT_NAMESPACE::Common::Status status(
      ONNX_LIGHT_NAMESPACE::Common::StatusCategory::CHECKER,
      ONNX_LIGHT_NAMESPACE::Common::StatusCode::INVALID_ARGUMENT, "bad arg");
  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(status.Category(), ONNX_LIGHT_NAMESPACE::Common::StatusCategory::CHECKER);
  EXPECT_EQ(status.Code(), ONNX_LIGHT_NAMESPACE::Common::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.ErrorMessage(), "bad arg");
  EXPECT_NE(status.ToString().find("[CheckerError]"), std::string::npos);
  EXPECT_NE(status.ToString().find("INVALID_ARGUMENT"), std::string::npos);
}

TEST(onnx_common, PathScopedResourceAndEndianHelpers) {
  namespace fs = std::filesystem;

  const fs::path path = ONNX_LIGHT_NAMESPACE::utf8_to_path("folder/model.onnx");
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::path_to_utf8(path), path.string());

  const std::uint32_t probe = 1;
  const bool expected_little_endian =
      reinterpret_cast<const std::uint8_t *>(&probe)[0] == static_cast<std::uint8_t>(1);
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::is_processor_little_endian(), expected_little_endian);

  CloseCounter() = 0;
  {
    ONNX_LIGHT_NAMESPACE::ScopedResource<CountCloseTraits> scoped(3);
    EXPECT_EQ(scoped.get(), 3);
    EXPECT_EQ(scoped.release(), 3);
    EXPECT_EQ(CloseCounter(), 0);
  }
  EXPECT_EQ(CloseCounter(), 0);
  {
    ONNX_LIGHT_NAMESPACE::ScopedResource<CountCloseTraits> scoped(4);
    EXPECT_EQ(scoped.get(), 4);
  }
  EXPECT_EQ(CloseCounter(), 4);

  int scope_exit_counter = 0;
  {
    ONNX_LIGHT_NAMESPACE::ScopeExit on_exit(
        [&scope_exit_counter]() noexcept { ++scope_exit_counter; });
    EXPECT_EQ(scope_exit_counter, 0);
  }
  EXPECT_EQ(scope_exit_counter, 1);
}

TEST(onnx_common, ProtoUtilAndFileUtils) {
  namespace fs = std::filesystem;

  FunctionProto function;
  function.set_domain(ONNX_LIGHT_NAMESPACE::AI_ONNX_DOMAIN);
  function.set_name("Add");
  function.set_overload("float");
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::GetFunctionImplId(function), "::Add::float");

  NodeProto node;
  node.set_domain("custom");
  node.set_op_type("Do");
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::GetCalleeId(node), "custom::Do");

  ModelProto model;
  model.add_graph()->set_name("loaded");
  model.set_doc_string(std::string(16384, 'x'));
  std::string serialized;
  model.SerializeToString(serialized);

  const std::string filename = "onnx_light_common_file_utils_\xe6\xa8\xa1\xe5\x9e\x8b.onnx";
  const fs::path file_path = fs::current_path() / ONNX_LIGHT_NAMESPACE::utf8_to_path(filename);
  const std::string proto_path = ONNX_LIGHT_NAMESPACE::path_to_utf8(file_path);
  {
    std::ofstream out(file_path, std::ios::binary);
    out.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
  }

  ModelProto loaded;
  ONNX_LIGHT_NAMESPACE::LoadProtoFromPath(proto_path, loaded);
  EXPECT_TRUE(loaded.has_graph());
  EXPECT_EQ(loaded.ref_graph().ref_name(), "loaded");
  EXPECT_EQ(loaded.ref_doc_string(), model.ref_doc_string());

  {
    std::ofstream out(file_path, std::ios::binary | std::ios::app);
    out.write("\0\0\0", 3);
  }
  EXPECT_THROW(ONNX_LIGHT_NAMESPACE::LoadProtoFromPath(proto_path, loaded), std::runtime_error);

  fs::remove(file_path);
  EXPECT_THROW(ONNX_LIGHT_NAMESPACE::LoadProtoFromPath(proto_path, loaded), std::runtime_error);
}

TEST(onnx_common, TensorHelpers) {
  ONNX_LIGHT_NAMESPACE::Tensor tensor;
  tensor.sizes() = {2, 3, 4};
  tensor.elem_type() = static_cast<int32_t>(ONNX_LIGHT_NAMESPACE::TensorProto::DataType::INT64);
  tensor.int64s() = {1, 2, 3, 4, 5, 6};
  tensor.setName("weights");
  tensor.set_segment_begin_and_end(1, 7);
  tensor.external_data().push_back({"location", "weights.bin"});

  EXPECT_EQ(tensor.elem_num(), 24);
  EXPECT_EQ(tensor.size_from_dim(1), 12);
  EXPECT_EQ(tensor.size_from_dim(-1), 4);
  EXPECT_TRUE(tensor.hasName());
  EXPECT_EQ(tensor.name(), "weights");
  EXPECT_TRUE(tensor.is_segment());
  EXPECT_EQ(tensor.segment_begin(), 1);
  EXPECT_EQ(tensor.segment_end(), 7);
  EXPECT_EQ(tensor.data<int64_t>()[0], 1);
  EXPECT_EQ(tensor.external_data().front().first, "location");

  float raw_value = 3.5f;
  tensor.set_raw_data(std::string(reinterpret_cast<const char *>(&raw_value), sizeof(raw_value)));
  EXPECT_TRUE(tensor.is_raw_data());
  EXPECT_FLOAT_EQ(*tensor.data<float>(), 3.5f);

  ONNX_LIGHT_NAMESPACE::Tensor string_tensor;
  string_tensor.strings().push_back("abc");
  EXPECT_EQ(string_tensor.data<std::string>()[0], "abc");
  string_tensor.set_raw_data("x");
  EXPECT_THROW(static_cast<void>(string_tensor.data<std::string>()),
               ONNX_LIGHT_NAMESPACE::assert_error);
}

TEST(onnx_common, TensorElemNumErrors) {
  ONNX_LIGHT_NAMESPACE::Tensor negative_tensor;
  negative_tensor.sizes() = {2, -3};
  EXPECT_THROW(static_cast<void>(negative_tensor.elem_num()), ONNX_LIGHT_NAMESPACE::tensor_error);

  ONNX_LIGHT_NAMESPACE::Tensor overflow_tensor;
  overflow_tensor.sizes() = {std::numeric_limits<int64_t>::max(), 2};
  EXPECT_THROW(static_cast<void>(overflow_tensor.elem_num()), ONNX_LIGHT_NAMESPACE::tensor_error);
  EXPECT_THROW(static_cast<void>(overflow_tensor.size_from_dim(0)),
               ONNX_LIGHT_NAMESPACE::tensor_error);
}

#ifdef _WIN32
TEST(onnx_common, Utf8WideStringConversion) {
  const std::u8string utf8_text = u8"世界，你好！";
  std::string utf8_test_string(utf8_text.begin(), utf8_text.end());
  EXPECT_EQ(ONNX_LIGHT_NAMESPACE::wstring_to_utf8str(
                ONNX_LIGHT_NAMESPACE::utf8str_to_wstring(utf8_test_string)),
            utf8_test_string);
}
#endif

#if defined(_WIN32) && !defined(ONNX_NO_EXCEPTIONS)
TEST(onnx_common, Utf8InvalidBytesRejected) {
  const std::u8string utf8_text = u8"世界，你好！";
  std::string valid_utf8_str(utf8_text.begin(), utf8_text.end());
  std::wstring wide_string = ONNX_LIGHT_NAMESPACE::utf8str_to_wstring(valid_utf8_str);
  std::string malformed_utf8_data(reinterpret_cast<const char *>(wide_string.c_str()),
                                  sizeof(std::wstring::value_type) * wide_string.size());
  EXPECT_THROW(ONNX_LIGHT_NAMESPACE::utf8str_to_wstring(malformed_utf8_data), std::runtime_error);
}
#endif
