/*
 * Loads an ONNX model with embedded weights through the onnx-light C API and
 * runs it twice through the same session with inputs of different shapes.
 *
 * The model computes Y = X @ W + B and I = ArgMax(Y, axis=1) with
 * X: float[N, 3], W: float[3, 2], B: float[2], Y: float[N, 2], I: int64[N].
 * The bytes below were produced by serializing that model with onnx-light.
 */
#include <onnx_c_api/onnx_light_c.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

static const unsigned char kModel[] = {
    0x08, 0x09, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x12, 0x3a, 0xd8, 0x01, 0x0a, 0x12, 0x0a, 0x01, 0x58,
    0x0a, 0x01, 0x57, 0x12, 0x02, 0x58, 0x57, 0x22, 0x06, 0x4d, 0x61, 0x74, 0x4d, 0x75, 0x6c, 0x0a,
    0x0f, 0x0a, 0x02, 0x58, 0x57, 0x0a, 0x01, 0x42, 0x12, 0x01, 0x59, 0x22, 0x03, 0x41, 0x64, 0x64,
    0x0a, 0x2c, 0x0a, 0x01, 0x59, 0x12, 0x01, 0x49, 0x22, 0x06, 0x41, 0x72, 0x67, 0x4d, 0x61, 0x78,
    0x2a, 0x0b, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0xa0, 0x01, 0x02, 0x18, 0x01, 0x2a, 0x0f, 0x0a,
    0x08, 0x6b, 0x65, 0x65, 0x70, 0x64, 0x69, 0x6d, 0x73, 0xa0, 0x01, 0x02, 0x18, 0x00, 0x12, 0x0d,
    0x63, 0x5f, 0x61, 0x70, 0x69, 0x5f, 0x65, 0x78, 0x61, 0x6d, 0x70, 0x6c, 0x65, 0x2a, 0x23, 0x08,
    0x03, 0x08, 0x02, 0x10, 0x01, 0x42, 0x01, 0x57, 0x4a, 0x18, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00,
    0x80, 0xbf, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00,
    0x80, 0x3e, 0x2a, 0x11, 0x08, 0x02, 0x10, 0x01, 0x42, 0x01, 0x42, 0x4a, 0x08, 0x00, 0x00, 0x00,
    0x3f, 0x00, 0x00, 0x80, 0xbf, 0x5a, 0x14, 0x0a, 0x01, 0x58, 0x12, 0x0f, 0x0a, 0x0d, 0x08, 0x01,
    0x12, 0x09, 0x0a, 0x03, 0x12, 0x01, 0x4e, 0x0a, 0x02, 0x08, 0x03, 0x62, 0x14, 0x0a, 0x01, 0x59,
    0x12, 0x0f, 0x0a, 0x0d, 0x08, 0x01, 0x12, 0x09, 0x0a, 0x03, 0x12, 0x01, 0x4e, 0x0a, 0x02, 0x08,
    0x02, 0x62, 0x10, 0x0a, 0x01, 0x49, 0x12, 0x0b, 0x0a, 0x09, 0x08, 0x07, 0x12, 0x05, 0x0a, 0x03,
    0x12, 0x01, 0x4e,
};

static const float kW[3][2] = {{1.0f, -1.0f}, {0.5f, 2.0f}, {-2.0f, 0.25f}};
static const float kB[2] = {0.5f, -1.0f};

static int report(OnnxLightStatus status, OnnxLightError *error, const char *what) {
  fprintf(stderr, "%s failed with status %d: %s\n", what, (int)status,
          onnx_light_error_message(error));
  onnx_light_error_release(error);
  return 1;
}

/* Checks the outputs against a straightforward C implementation of the model. */
static int check(const OnnxLightResult *result, const float *x, int64_t n) {
  OnnxLightTensor y, i;
  int64_t row;
  if (onnx_light_result_output_count(result) != 2 ||
      onnx_light_result_output(result, 0, &y) != ONNX_LIGHT_STATUS_OK ||
      onnx_light_result_output(result, 1, &i) != ONNX_LIGHT_STATUS_OK)
    return 1;
  if (strcmp(y.name, "Y") != 0 || y.dtype != ONNX_LIGHT_DTYPE_FLOAT || y.rank != 2 ||
      y.dims[0] != n || y.dims[1] != 2 || y.byte_length != (size_t)n * 2 * sizeof(float))
    return 1;
  if (strcmp(i.name, "I") != 0 || i.dtype != ONNX_LIGHT_DTYPE_INT64 || i.rank != 1 ||
      i.dims[0] != n || i.byte_length != (size_t)n * sizeof(int64_t))
    return 1;
  for (row = 0; row < n; ++row) {
    const float *values = (const float *)y.data + row * 2;
    int64_t column;
    printf("  Y[%d] = [% .4f, % .4f]  I[%d] = %d\n", (int)row, values[0], values[1], (int)row,
           (int)((const int64_t *)i.data)[row]);
    for (column = 0; column < 2; ++column) {
      float expected = kB[column];
      int k;
      for (k = 0; k < 3; ++k)
        expected += x[row * 3 + k] * kW[k][column];
      if (fabsf(values[column] - expected) > 1e-5f)
        return 1;
    }
    if (((const int64_t *)i.data)[row] != (values[1] > values[0] ? 1 : 0))
      return 1;
  }
  return 0;
}

static int run(OnnxLightSession *session, const float *x, int64_t n) {
  const int64_t dims[2] = {n, 3};
  OnnxLightTensor input;
  OnnxLightResult *result = NULL;
  OnnxLightError *error = NULL;
  OnnxLightStatus status;
  int failed;

  input.name = "X";
  input.dtype = ONNX_LIGHT_DTYPE_FLOAT;
  input.dims = dims;
  input.rank = 2;
  input.data = x;
  input.byte_length = (size_t)n * 3 * sizeof(float);
  status = onnx_light_session_run(session, &input, 1, &result, &error);
  if (status != ONNX_LIGHT_STATUS_OK)
    return report(status, error, "onnx_light_session_run");
  failed = check(result, x, n);
  onnx_light_result_release(result);
  if (failed)
    fprintf(stderr, "unexpected outputs for N=%d\n", (int)n);
  return failed;
}

int main(void) {
  static const float x1[2 * 3] = {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 1.0f};
  static const float x2[3 * 3] = {1.0f, 0.0f, 0.0f, 2.0f, 2.0f, 2.0f, 1.0f, -1.0f, 0.5f};
  OnnxLightSession *session = NULL;
  OnnxLightError *error = NULL;
  OnnxLightStatus status;
  int failed;

  if (onnx_light_c_api_version() != ONNX_LIGHT_C_API_VERSION) {
    fprintf(stderr, "ABI version mismatch: header %u, library %u\n",
            (unsigned)ONNX_LIGHT_C_API_VERSION, (unsigned)onnx_light_c_api_version());
    return 1;
  }
  status = onnx_light_session_create(kModel, sizeof(kModel), &session, &error);
  if (status != ONNX_LIGHT_STATUS_OK)
    return report(status, error, "onnx_light_session_create");

  printf("first run (N=2)\n");
  failed = run(session, x1, 2);
  if (!failed) {
    printf("second run (N=3)\n");
    failed = run(session, x2, 3);
  }
  onnx_light_session_destroy(session);
  if (!failed)
    printf("OK\n");
  return failed;
}
