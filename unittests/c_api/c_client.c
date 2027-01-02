/* C client compiled as C to check that the public header is valid C. */
#include "onnx_c_api/onnx_light_c.h"

#include <string.h>

int c_client_run_twice(const void *model, size_t model_length, const float *x1, int64_t n1,
                       const float *x2, int64_t n2, float *y1, int64_t *i1, float *y2, int64_t *i2);

static int run_once(OnnxLightSession *session, const float *x, int64_t n, float *y, int64_t *i) {
  const int64_t dims[2] = {n, 3};
  OnnxLightTensor input;
  OnnxLightTensor output;
  OnnxLightResult *result = NULL;
  int failed = 1;

  input.name = "X";
  input.dtype = ONNX_LIGHT_DTYPE_FLOAT;
  input.dims = dims;
  input.rank = 2;
  input.data = x;
  input.byte_length = (size_t)n * 3 * sizeof(float);
  if (onnx_light_session_run(session, &input, 1, &result, NULL) != ONNX_LIGHT_STATUS_OK)
    return 1;
  if (onnx_light_result_output_count(result) == 2 &&
      onnx_light_result_output(result, 0, &output) == ONNX_LIGHT_STATUS_OK &&
      output.dtype == ONNX_LIGHT_DTYPE_FLOAT &&
      output.byte_length == (size_t)n * 2 * sizeof(float)) {
    if (output.byte_length > 0)
      memcpy(y, output.data, output.byte_length);
    if (onnx_light_result_output(result, 1, &output) == ONNX_LIGHT_STATUS_OK &&
        output.dtype == ONNX_LIGHT_DTYPE_INT64 &&
        output.byte_length == (size_t)n * sizeof(int64_t)) {
      if (output.byte_length > 0)
        memcpy(i, output.data, output.byte_length);
      failed = 0;
    }
  }
  onnx_light_result_release(result);
  return failed;
}

/* Runs the model twice through one session and copies both outputs of each run. */
int c_client_run_twice(const void *model, size_t model_length, const float *x1, int64_t n1,
                       const float *x2, int64_t n2, float *y1, int64_t *i1, float *y2,
                       int64_t *i2) {
  OnnxLightSession *session = NULL;
  int failed;
  if (onnx_light_c_api_version() != ONNX_LIGHT_C_API_VERSION)
    return 1;
  if (onnx_light_session_create(model, model_length, &session, NULL) != ONNX_LIGHT_STATUS_OK)
    return 1;
  failed = run_once(session, x1, n1, y1, i1) || run_once(session, x2, n2, y2, i2);
  onnx_light_session_destroy(session);
  return failed;
}
