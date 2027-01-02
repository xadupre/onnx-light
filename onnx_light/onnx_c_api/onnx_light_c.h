/**
 * @file onnx_light_c.h
 * @brief Versioned C ABI loading an ONNX model and running it on CPU.
 *
 * The header is valid C99 and C++ and exposes no C++ type. Every public
 * symbol starts with ``onnx_light_``, every type with ``OnnxLight`` and every
 * macro with ``ONNX_LIGHT_``. The library is built by the opt-in CMake target
 * ``onnx_light::lib_onnx_light_c`` (option ``ONNX_LIGHT_BUILD_C_API``).
 *
 * **Tensors.** Tensors crossing the boundary are dense, contiguous, row-major
 * and in native byte order. Only ``FLOAT`` and ``INT64`` are accepted; the
 * values inside the graph are not restricted. A rank of zero denotes a scalar
 * and a zero extent denotes an empty tensor. Input buffers are read during
 * :c:func:`onnx_light_session_run` only and copied; outputs are copied into
 * the result.
 *
 * **Ownership.** Every handle returned through an output pointer is owned by
 * the caller and must be released with the matching function:
 * :c:func:`onnx_light_session_destroy`, :c:func:`onnx_light_result_release`
 * and :c:func:`onnx_light_error_release`. The release functions accept
 * ``NULL``. A session retains no pointer to the model bytes. A result is
 * independent from the session: it remains valid after later runs and after
 * the session is destroyed. The views returned by
 * :c:func:`onnx_light_result_output` borrow from the result and remain valid
 * until the result is released.
 *
 * **Errors.** Every fallible function returns an ``OnnxLightStatus``.
 * ``ONNX_LIGHT_STATUS_OK`` means success. On failure no session or result is
 * published (the output handle is set to ``NULL``) and, when the ``error``
 * argument is not ``NULL``, ``*error`` receives an owned diagnostic, or
 * ``NULL`` if the diagnostic itself could not be allocated. No C++ exception
 * crosses the ABI. Input validation errors are reported before execution
 * starts and leave the session usable. A failure after execution starts marks
 * the session unusable: later runs return ``ONNX_LIGHT_STATUS_SESSION_UNUSABLE``.
 *
 * **Threading.** Callers serialize every access to a session, including its
 * destruction. Distinct sessions, results and diagnostics may be used from
 * different threads. Results and diagnostics are immutable until released.
 */
#ifndef ONNX_LIGHT_C_API_ONNX_LIGHT_C_H
#define ONNX_LIGHT_C_API_ONNX_LIGHT_C_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(ONNX_LIGHT_C_API_BUILD)
#define ONNX_LIGHT_C_API __declspec(dllexport)
#else
#define ONNX_LIGHT_C_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define ONNX_LIGHT_C_API __attribute__((visibility("default")))
#else
#define ONNX_LIGHT_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** ABI version implemented by this header. */
#define ONNX_LIGHT_C_API_VERSION 1u

/** Status code returned by every fallible function. */
typedef int32_t OnnxLightStatus;

/** The call succeeded. */
#define ONNX_LIGHT_STATUS_OK 0
/** An argument is invalid: null pointer, unknown, missing or duplicate input, dtype, shape or
 * buffer length mismatch. The session remains usable. */
#define ONNX_LIGHT_STATUS_INVALID_ARGUMENT 1
/** The model bytes cannot be parsed or the runtime cannot prepare the model. */
#define ONNX_LIGHT_STATUS_INVALID_MODEL 2
/** The model is valid but uses a feature this ABI does not support, such as external data or a
 * graph input or output that is not a ``FLOAT`` or ``INT64`` tensor. */
#define ONNX_LIGHT_STATUS_UNSUPPORTED 3
/** Execution failed after it started; the session is now unusable. */
#define ONNX_LIGHT_STATUS_EXECUTION_FAILED 4
/** The session failed during an earlier run and cannot run again. */
#define ONNX_LIGHT_STATUS_SESSION_UNUSABLE 5
/** A memory allocation failed. */
#define ONNX_LIGHT_STATUS_OUT_OF_MEMORY 6
/** An unexpected internal error occurred. */
#define ONNX_LIGHT_STATUS_INTERNAL 7

/** Element type code of a 32-bit float tensor, equal to ``TensorProto::FLOAT``. */
#define ONNX_LIGHT_DTYPE_FLOAT 1
/** Element type code of a 64-bit signed integer tensor, equal to ``TensorProto::INT64``. */
#define ONNX_LIGHT_DTYPE_INT64 7

/** Opaque session owning a parsed model and its prepared runtime. */
typedef struct OnnxLightSession OnnxLightSession;
/** Opaque owning handle on the outputs of one run. */
typedef struct OnnxLightResult OnnxLightResult;
/** Opaque owned diagnostic: a status and a message. */
typedef struct OnnxLightError OnnxLightError;

/**
 * Describes a dense tensor crossing the boundary.
 *
 * As an input, every pointer is borrowed from the caller for the duration of
 * the call. As an output view, every pointer is borrowed from the result.
 * ``dims`` may be ``NULL`` when ``rank`` is zero and ``data`` may be ``NULL``
 * when ``byte_length`` is zero.
 */
typedef struct OnnxLightTensor {
  /** Null-terminated value name. */
  const char *name;
  /** ``ONNX_LIGHT_DTYPE_FLOAT`` or ``ONNX_LIGHT_DTYPE_INT64``. */
  int32_t dtype;
  /** ``rank`` nonnegative dimensions. */
  const int64_t *dims;
  /** Number of dimensions, zero for a scalar. */
  size_t rank;
  /** Contiguous row-major elements in native byte order. */
  const void *data;
  /** Exact size of ``data`` in bytes: the element count times the element size. */
  size_t byte_length;
} OnnxLightTensor;

/** Returns the ABI version implemented by the loaded library. */
ONNX_LIGHT_C_API uint32_t onnx_light_c_api_version(void);

/**
 * Parses serialized ONNX bytes and prepares a reusable session.
 *
 * The bytes are copied; the caller may free them once the call returns.
 * External tensor data is rejected with ``ONNX_LIGHT_STATUS_UNSUPPORTED``
 * without resolving any path or opening any file. Every graph input and
 * output must be a ``FLOAT`` or ``INT64`` tensor. A graph input backed by an
 * initializer must use a dense tensor initializer matching its declaration;
 * other initializer kinds are rejected with ``ONNX_LIGHT_STATUS_UNSUPPORTED``.
 *
 * @param model_bytes serialized ``ModelProto``
 * @param model_byte_length size of ``model_bytes``, at most ``INT32_MAX``
 * @param session receives the new session, or ``NULL`` on failure
 * @param error optional, receives a diagnostic on failure
 * @return a status code
 */
ONNX_LIGHT_C_API OnnxLightStatus onnx_light_session_create(const void *model_bytes,
                                                           size_t model_byte_length,
                                                           OnnxLightSession **session,
                                                           OnnxLightError **error);

/** Destroys a session. Results created by the session remain valid. Accepts ``NULL``. */
ONNX_LIGHT_C_API void onnx_light_session_destroy(OnnxLightSession *session);

/**
 * Runs the session once with named inputs and returns its outputs.
 *
 * Every graph input that is not an initializer must be provided exactly once;
 * an input backed by an initializer may be provided to override it. Inputs
 * are validated against the declared dtypes and shapes, symbolic dimensions
 * must bind consistently (including through the defaults of omitted inputs),
 * and buffer lengths must match exactly.
 *
 * @param session session to run
 * @param inputs ``input_count`` input tensors, ``NULL`` when ``input_count`` is zero
 * @param input_count number of inputs
 * @param result receives the outputs in graph declaration order, or ``NULL`` on failure
 * @param error optional, receives a diagnostic on failure
 * @return a status code
 */
ONNX_LIGHT_C_API OnnxLightStatus onnx_light_session_run(OnnxLightSession *session,
                                                        const OnnxLightTensor *inputs,
                                                        size_t input_count,
                                                        OnnxLightResult **result,
                                                        OnnxLightError **error);

/** Returns the number of outputs held by a result, zero for ``NULL``. */
ONNX_LIGHT_C_API size_t onnx_light_result_output_count(const OnnxLightResult *result);

/**
 * Fills ``output`` with a view on the output at ``index``.
 *
 * @return ``ONNX_LIGHT_STATUS_INVALID_ARGUMENT`` if a pointer is ``NULL`` or the index is out of
 *         range, ``ONNX_LIGHT_STATUS_OK`` otherwise
 */
ONNX_LIGHT_C_API OnnxLightStatus onnx_light_result_output(const OnnxLightResult *result,
                                                          size_t index, OnnxLightTensor *output);

/** Releases a result and every view on it. Accepts ``NULL``. */
ONNX_LIGHT_C_API void onnx_light_result_release(OnnxLightResult *result);

/** Returns the status held by a diagnostic, ``ONNX_LIGHT_STATUS_OK`` for ``NULL``. */
ONNX_LIGHT_C_API OnnxLightStatus onnx_light_error_status(const OnnxLightError *error);

/** Returns the null-terminated message of a diagnostic, an empty string for ``NULL``. */
ONNX_LIGHT_C_API const char *onnx_light_error_message(const OnnxLightError *error);

/** Releases a diagnostic. Accepts ``NULL``. */
ONNX_LIGHT_C_API void onnx_light_error_release(OnnxLightError *error);

#ifdef __cplusplus
}
#endif

#endif // ONNX_LIGHT_C_API_ONNX_LIGHT_C_H
