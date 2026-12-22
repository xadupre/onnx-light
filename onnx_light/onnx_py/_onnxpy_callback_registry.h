// Python callables retained by native objects, released before interpreter finalization.
#pragma once

#include <algorithm>
#include <memory>
#include <mutex>
#include <nanobind/nanobind.h>
#include <vector>

namespace onnxpy_callbacks {

namespace nb = nanobind;

inline std::mutex &RegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

inline std::vector<std::weak_ptr<nb::object>> &Registry() {
  static std::vector<std::weak_ptr<nb::object>> registry;
  return registry;
}

// Native objects are invisible to Python's cycle collector. A callable whose globals or closure
// reach the native object retaining it would therefore survive interpreter shutdown and be
// reported by nanobind as a leak. Every retained callable is tracked here and dropped by an
// atexit hook, which runs while modules are still intact.
class PythonCallback {
public:
  PythonCallback() = default;

  PythonCallback(nb::object fn)
      : fn_(new nb::object(std::move(fn)), [](nb::object *value) {
          // Native sessions copy and release callbacks while the GIL is released.
          if (!nb::is_alive()) {
            value->release();
            delete value;
            return;
          }
          nb::gil_scoped_acquire gil;
          delete value;
        }) {
    std::lock_guard<std::mutex> lock(RegistryMutex());
    auto &registry = Registry();
    registry.erase(std::remove_if(registry.begin(), registry.end(),
                                  [](const std::weak_ptr<nb::object> &w) { return w.expired(); }),
                   registry.end());
    registry.push_back(fn_);
  }

  // Returns the callable, or None once it was released at interpreter exit.
  nb::object get() const {
    if (!fn_ || !fn_->is_valid())
      return nb::none();
    return *fn_;
  }

  bool valid() const { return fn_ && fn_->is_valid(); }

private:
  std::shared_ptr<nb::object> fn_;
};

inline void ReleaseAll() {
  std::vector<std::shared_ptr<nb::object>> alive;
  {
    std::lock_guard<std::mutex> lock(RegistryMutex());
    for (const auto &weak : Registry())
      if (auto callback = weak.lock())
        alive.push_back(std::move(callback));
    Registry().clear();
  }
  for (const auto &callback : alive)
    callback->reset();
}

inline void InstallExitHook() {
  nb::module_::import_("atexit").attr("register")(nb::cpp_function([]() { ReleaseAll(); }));
}

} // namespace onnxpy_callbacks
