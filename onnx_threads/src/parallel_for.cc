// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_threads/parallel_for.h"

#include "check.h"
#include "onnx_threads/cpu_executor.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>

#if !defined(_WIN32)
#include <unistd.h>
#else
#define NOMINMAX
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ONNX_LIGHT_NAMESPACE::core::runtime {
namespace {

uintptr_t CurrentProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<uintptr_t>(GetCurrentProcessId());
#else
  return static_cast<uintptr_t>(getpid());
#endif
}

void CpuRelax() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM))
  __yield();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ volatile("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

std::chrono::steady_clock::duration SpinDuration(uint64_t duration_ns) noexcept {
  const uint64_t maximum = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  return std::chrono::nanoseconds(static_cast<int64_t>(std::min(duration_ns, maximum)));
}

} // namespace

int64_t ParallelForThreadCount() noexcept {
  if (const CpuExecutor *executor = CurrentCpuExecutor(); executor != nullptr) {
    return static_cast<int64_t>(executor->effective_threads());
  }
  static const int64_t thread_count = static_cast<int32_t>(DefaultCpuParticipantCount());
  return thread_count;
}

ThreadPool::ThreadPool(int64_t num_workers) : ThreadPool(num_workers, ThreadPoolOptions{}) {}

struct ThreadPool::BoundedRegion {
  void *context;
  void (*function)(void *, int64_t, int64_t);
  int64_t participants = 1;
  std::atomic<int64_t> remaining{0};
};

struct ThreadPool::BoundedWorker {
  BoundedRegion *region = nullptr;
  int64_t block = 0;
  std::atomic<bool> pending{false};
};

ThreadPool::ThreadPool(int64_t num_workers, ThreadPoolOptions options)
    : options_(std::move(options)) {
  if (num_workers < 0) {
    num_workers = 0;
  }
  worker_work_.reserve(static_cast<size_t>(num_workers));
  for (int64_t i = 0; i < num_workers; ++i) {
    worker_work_.push_back(std::make_unique<std::condition_variable>());
    if (options_.allow_nested_parallelism) {
      bounded_workers_.push_back(std::make_unique<BoundedWorker>());
    }
  }
  workers_.reserve(static_cast<size_t>(num_workers));
  try {
    for (int64_t i = 0; i < num_workers; ++i) {
      workers_.emplace_back([this, i]() { WorkerLoop(i); });
    }
  } catch (const std::system_error &) {
    StopAndJoin();
    throw;
  }
  if (!workers_.empty()) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_started_.wait(
        lock, [this]() { return started_workers_ == static_cast<int64_t>(workers_.size()); });
    if (!startup_error_.empty()) {
      const std::string error = startup_error_;
      lock.unlock();
      StopAndJoin();
      throw std::runtime_error(error);
    }
  }
}

ThreadPool::~ThreadPool() { StopAndJoin(); }

void ThreadPool::StopAndJoin() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_.store(true, std::memory_order_release);
    generation_.fetch_add(1, std::memory_order_release);
  }
  for (const auto &worker : worker_work_) {
    worker->notify_one();
  }
  for (std::thread &worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

bool &ThreadPool::InPoolFlag() noexcept {
  thread_local bool in_pool = false;
  return in_pool;
}

bool ThreadPool::InPool() noexcept { return InPoolFlag(); }

ThreadPool *&ThreadPool::CurrentBoundedPool() noexcept {
  thread_local ThreadPool *pool = nullptr;
  return pool;
}

bool ThreadPool::SpinForWork(uint64_t last_generation, int64_t worker_index) const noexcept {
  const auto work_available = [this, last_generation, worker_index]() {
    if (options_.allow_nested_parallelism) {
      return bounded_workers_[static_cast<size_t>(worker_index)]->pending.load(
          std::memory_order_acquire);
    }
    const uint64_t generation = generation_.load(std::memory_order_acquire);
    if ((generation & 1) != 0 || generation == last_generation) {
      return false;
    }
    return worker_index < active_workers_.load(std::memory_order_acquire) &&
           generation_.load(std::memory_order_acquire) == generation;
  };
  if (options_.spin_iterations != 0) {
    for (uint64_t spin = 0; spin < options_.spin_iterations; ++spin) {
      if (stop_.load(std::memory_order_acquire) || work_available()) {
        return true;
      }
      const uint64_t generation = generation_.load(std::memory_order_acquire);
      if (!options_.allow_nested_parallelism && (generation & 1) == 0 &&
          generation != last_generation) {
        return false;
      }
      CpuRelax();
    }
    return false;
  }
  if (options_.spin_duration_ns == 0) {
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() + SpinDuration(options_.spin_duration_ns);
  while (std::chrono::steady_clock::now() < deadline) {
    if (stop_.load(std::memory_order_acquire) || work_available()) {
      return true;
    }
    const uint64_t generation = generation_.load(std::memory_order_acquire);
    if (!options_.allow_nested_parallelism && (generation & 1) == 0 &&
        generation != last_generation) {
      return false;
    }
    CpuRelax();
  }
  return false;
}

bool ThreadPool::SpinForCompletion(const std::atomic<int64_t> &remaining) const noexcept {
  if (options_.spin_iterations != 0) {
    for (uint64_t spin = 0; spin < options_.spin_iterations; ++spin) {
      if (remaining.load(std::memory_order_acquire) == 0) {
        return true;
      }
      CpuRelax();
    }
    return false;
  }
  if (options_.spin_duration_ns == 0) {
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() + SpinDuration(options_.spin_duration_ns);
  while (std::chrono::steady_clock::now() < deadline) {
    if (remaining.load(std::memory_order_acquire) == 0) {
      return true;
    }
    CpuRelax();
  }
  return false;
}

void ThreadPool::RunErased(int64_t num_blocks, void *task_ctx, TaskFn task_fn) {
  if (num_blocks <= 0) {
    return;
  }
  if (options_.allow_nested_parallelism) {
    struct Context {
      void *context;
      TaskFn function;
      int64_t blocks;
    } context{task_ctx, task_fn, num_blocks};
    RunBounded(num_blocks, &context, [](void *opaque, int64_t block, int64_t participants) {
      const auto &call = *static_cast<Context *>(opaque);
      for (int64_t b = block; b < call.blocks; b += participants) {
        call.function(call.context, b);
      }
    });
    return;
  }
  if (workers_.empty() || num_blocks == 1 || InPool()) {
    for (int64_t b = 0; b < num_blocks; ++b) {
      task_fn(task_ctx, b);
    }
    return;
  }
  if (num_blocks > worker_count() + 1) {
    throw std::invalid_argument("ThreadPool num_blocks exceeds its participant capacity.");
  }
  std::lock_guard<std::mutex> region(region_mu_);
  {
    std::lock_guard<std::mutex> lock(mu_);
    // Odd generations mark publication in progress. The release store to
    // active_workers_ lets readers detect a count from a newer publication.
    generation_.fetch_add(1, std::memory_order_release);
    task_ctx_ = task_ctx;
    task_fn_ = task_fn;
    num_blocks_ = num_blocks;
    remaining_.store(num_blocks - 1, std::memory_order_relaxed);
    active_workers_.store(num_blocks - 1, std::memory_order_release);
    for (int64_t worker = 0; worker < num_blocks - 1; ++worker) {
      worker_work_[static_cast<size_t>(worker)]->notify_one();
    }
    // Publish the stable payload after all wakeups have been issued.
    generation_.fetch_add(1, std::memory_order_release);
  }

  bool &in_pool = InPoolFlag();
  const bool was_in_pool = in_pool;
  in_pool = true;
  task_fn(task_ctx, static_cast<int64_t>(0));
  in_pool = was_in_pool;

  if (SpinForCompletion(remaining_)) {
    return;
  }
  std::unique_lock<std::mutex> lock(mu_);
  cv_done_.wait(lock, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
}

int64_t ThreadPool::RunBounded(int64_t maximum_participants, void *context,
                               void (*function)(void *, int64_t, int64_t)) {
  if (!options_.allow_nested_parallelism || maximum_participants <= 0 || function == nullptr) {
    throw std::invalid_argument("ThreadPool bounded dispatch requires enabled nesting, a positive "
                                "participant limit, and a callback.");
  }
  // A foreign pool must not create another team or acquire locks in the opposite order.
  if (InPool() && CurrentBoundedPool() != this) {
    function(context, 0, 1);
    return 1;
  }
  std::unique_lock<std::mutex> root(region_mu_, std::defer_lock);
  if (CurrentBoundedPool() != this) {
    root.lock();
  }
  BoundedRegion region{context, function};
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < bounded_workers_.size() && region.participants < maximum_participants;
         ++i) {
      BoundedWorker &worker = *bounded_workers_[i];
      if (worker.region == nullptr) {
        worker.region = &region;
        worker.block = region.participants++;
      }
    }
    region.remaining.store(region.participants - 1, std::memory_order_relaxed);
    for (size_t i = 0; i < bounded_workers_.size(); ++i) {
      BoundedWorker &worker = *bounded_workers_[i];
      if (worker.region == &region) {
        worker.pending.store(true, std::memory_order_release);
        worker_work_[i]->notify_one();
      }
    }
  }
  ThreadPool *previous = CurrentBoundedPool();
  const bool was_in_pool = InPoolFlag();
  CurrentBoundedPool() = this;
  InPoolFlag() = true;
  function(context, 0, region.participants);
  InPoolFlag() = was_in_pool;
  CurrentBoundedPool() = previous;
  if (!SpinForCompletion(region.remaining)) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock,
                  [&region]() { return region.remaining.load(std::memory_order_acquire) == 0; });
  }
  return region.participants;
}

void ThreadPool::BoundedWorkerLoop(int64_t worker_index) {
  CurrentBoundedPool() = this;
  BoundedWorker &worker = *bounded_workers_[static_cast<size_t>(worker_index)];
  bool participated = false;
  for (;;) {
    if (!participated || !SpinForWork(0, worker_index)) {
      std::unique_lock<std::mutex> lock(mu_);
      worker_work_[static_cast<size_t>(worker_index)]->wait(lock, [&]() {
        return stop_.load(std::memory_order_acquire) ||
               worker.pending.load(std::memory_order_acquire);
      });
    }
    if (stop_.load(std::memory_order_acquire)) {
      return;
    }
    BoundedRegion *region = worker.region;
    region->function(region->context, worker.block, region->participants);
    {
      std::lock_guard<std::mutex> lock(mu_);
      worker.pending.store(false, std::memory_order_release);
      worker.region = nullptr;
      if (region->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        cv_done_.notify_all();
      }
    }
    participated = true;
  }
}

void ThreadPool::WorkerLoop(int64_t worker_index) {
  InPoolFlag() = true;
  std::string startup_error;
  if (options_.worker_start != nullptr &&
      !options_.worker_start(options_.worker_start_context, worker_index, startup_error) &&
      startup_error.empty()) {
    startup_error = "ThreadPool worker startup callback failed.";
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!startup_error.empty() && startup_error_.empty()) {
      startup_error_ = std::move(startup_error);
    }
    ++started_workers_;
  }
  cv_started_.notify_one();

  if (options_.allow_nested_parallelism) {
    BoundedWorkerLoop(worker_index);
    return;
  }

  uint64_t last_generation = 0;
  for (;;) {
    bool work_ready = false;
    if (worker_index < active_workers_.load(std::memory_order_acquire)) {
      for (;;) {
        work_ready = SpinForWork(last_generation, worker_index);
        if (work_ready) {
          break;
        }
        // A narrower region that does not admit this worker must not park it:
        // waking every parked worker for the next wide region is serialized.
        const uint64_t generation = generation_.load(std::memory_order_acquire);
        if ((generation & 1) != 0 || generation == last_generation ||
            worker_index < active_workers_.load(std::memory_order_acquire) ||
            generation_.load(std::memory_order_acquire) != generation) {
          break;
        }
        last_generation = generation;
      }
    }
    void *ctx = nullptr;
    TaskFn fn = nullptr;
    int64_t num_blocks = 0;
    if (stop_.load(std::memory_order_acquire)) {
      return;
    }
    if (work_ready) {
      const uint64_t generation = generation_.load(std::memory_order_acquire);
      if ((generation & 1) != 0 || generation == last_generation) {
        continue;
      }
      if (worker_index >= active_workers_.load(std::memory_order_acquire) ||
          generation_.load(std::memory_order_acquire) != generation) {
        continue;
      }
      // This worker belongs to the validated publication and has not completed
      // it. remaining_ therefore keeps the payload alive until after fn returns.
      last_generation = generation;
      ctx = task_ctx_;
      fn = task_fn_;
      num_blocks = num_blocks_;
    } else {
      std::unique_lock<std::mutex> lock(mu_);
      worker_work_[static_cast<size_t>(worker_index)]->wait(
          lock, [this, last_generation, worker_index]() {
            return stop_.load(std::memory_order_acquire) ||
                   (generation_.load(std::memory_order_acquire) != last_generation &&
                    worker_index < active_workers_.load(std::memory_order_acquire));
          });
      if (stop_.load(std::memory_order_acquire)) {
        return;
      }
      last_generation = generation_.load(std::memory_order_acquire);
      ctx = task_ctx_;
      fn = task_fn_;
      num_blocks = num_blocks_;
    }
    const int64_t block = worker_index + 1;
    if (block < num_blocks) {
      fn(ctx, block);
      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mu_);
        cv_done_.notify_one();
      }
    }
  }
}

namespace {

class GlobalThreadPoolState {
public:
  static_assert(std::atomic<uintptr_t>::is_always_lock_free,
                "Fork-safe global pool publication requires lock-free process state.");

  GlobalThreadPoolState()
      : process_state_(StableState(CurrentProcessId())),
        pool_(new ThreadPool(ParallelForThreadCount() - 1)) {}

  ~GlobalThreadPoolState() {
    if (process_state_.load(std::memory_order_acquire) == StableState(CurrentProcessId())) {
      delete pool_;
    }
  }

  ThreadPool &Get() {
    const uintptr_t process_id = CurrentProcessId();
    const uintptr_t stable_state = StableState(process_id);
    for (;;) {
      uintptr_t state = process_state_.load(std::memory_order_acquire);
      if (state == stable_state) {
        return *pool_;
      }
      if (state == ResettingState(process_id)) {
        CpuRelax();
        continue;
      }
      if (!process_state_.compare_exchange_weak(state, ResettingState(process_id),
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
        continue;
      }
      ResetGuard reset_guard(process_state_, state);
      // The inherited pool owns joinable std::thread objects whose workers
      // do not survive fork. Leave it untouched and create child-owned state.
      pool_ = new ThreadPool(ParallelForThreadCount() - 1);
      process_state_.store(stable_state, std::memory_order_release);
      reset_guard.Commit();
      return *pool_;
    }
  }

private:
  class ResetGuard {
  public:
    ResetGuard(std::atomic<uintptr_t> &state, uintptr_t previous_state) noexcept
        : state_(state), previous_state_(previous_state) {}

    ~ResetGuard() {
      if (!committed_) {
        state_.store(previous_state_, std::memory_order_release);
      }
    }

    void Commit() noexcept { committed_ = true; }

  private:
    std::atomic<uintptr_t> &state_;
    uintptr_t previous_state_;
    bool committed_ = false;
  };

  static uintptr_t StableState(uintptr_t process_id) noexcept { return process_id << 1; }
  static uintptr_t ResettingState(uintptr_t process_id) noexcept {
    return StableState(process_id) | 1;
  }

  std::atomic<uintptr_t> process_state_;
  ThreadPool *pool_;
};

} // namespace

ThreadPool &GlobalThreadPool() {
  static GlobalThreadPoolState state;
  return state.Get();
}

namespace {

struct ParallelRange {
  void *task_ctx;
  detail::ParallelRangeFn task_fn;
  int64_t base_block_size;
  int64_t extra_blocks;
};

void RunParallelBlock(ParallelRange &range, int64_t block_index) {
  const int64_t begin =
      block_index * range.base_block_size + std::min(block_index, range.extra_blocks);
  const int64_t end = begin + range.base_block_size + (block_index < range.extra_blocks ? 1 : 0);
  range.task_fn(range.task_ctx, begin, end);
}

} // namespace

namespace detail {

void ParallelForErased(int64_t total, int64_t minimum_elements, void *task_ctx,
                       ParallelRangeFn task_fn) {
  if (total <= 0) {
    return;
  }
  onnx_threads::detail::EnforceInvalid(minimum_elements > 0,
                                       "ParallelFor minimum_elements must be positive, got ",
                                       minimum_elements, ".");
  // Inside a session run the leased executor is installed on the calling
  // thread; dispatching through it is what makes the session policy effective.
  // The process-wide pool below only serves standalone callers that run
  // outside any executor scope.
  if (CpuExecutor *executor = CurrentCpuExecutor(); executor != nullptr) {
    executor->ParallelFor(total, minimum_elements, task_ctx, task_fn);
    return;
  }
  const int64_t max_threads = ParallelForThreadCount();
  if (total < minimum_elements || total == 1 || max_threads <= 1) {
    task_fn(task_ctx, static_cast<int64_t>(0), total);
    return;
  }

  // The crossover only decides whether to dispatch; participants determine the block grain.
  const int64_t num_blocks = std::min(max_threads, total);

  ParallelRange range{
      task_ctx,
      task_fn,
      total / num_blocks,
      total % num_blocks,
  };
  GlobalThreadPool().Run(num_blocks,
                         [&range](int64_t block_index) { RunParallelBlock(range, block_index); });
}

void ParallelForErasedProfiled(int64_t total, int64_t minimum_elements, void *task_ctx,
                               ParallelRangeFn task_fn, ParallelRegionCollector *collector,
                               std::string_view label, std::source_location location) {
  if (total <= 0) {
    return;
  }
  onnx_threads::detail::EnforceInvalid(minimum_elements > 0,
                                       "ParallelFor minimum_elements must be positive, got ",
                                       minimum_elements, ".");
  if (CpuExecutor *executor = CurrentCpuExecutor(); executor != nullptr) {
    executor->ParallelFor(total, minimum_elements, task_ctx, task_fn, 0, collector, label,
                          location);
    return;
  }

  const auto start = std::chrono::steady_clock::now();
  const std::optional<uint64_t> process_cpu_start = ReadProcessCpuTimeNs();
  const HardwareCounterMeasurement counter_measurement = collector->BeginHardwareCounters();
  const uint64_t region_id = NextParallelRegionId();
  const uint64_t parent_region_id = CurrentParallelRegionId();
  const uint64_t run_id = CurrentParallelRegionRunId();
  const std::thread::id calling_thread_id = std::this_thread::get_id();
  const int64_t max_threads = ParallelForThreadCount();
  uint32_t admitted = 1;
  const bool nested_inline = ThreadPool::InParallelRegion();
  int64_t grain_size = total;
  if (total < minimum_elements || total == 1 || max_threads <= 1) {
    ParallelRegionCollectorScope collector_scope(collector, run_id, region_id);
    task_fn(task_ctx, static_cast<int64_t>(0), total);
  } else {
    const int64_t num_blocks = std::min(max_threads, total);
    grain_size = total / num_blocks;
    admitted = nested_inline ? 1 : static_cast<uint32_t>(num_blocks);
    ParallelRange range{
        task_ctx,
        task_fn,
        grain_size,
        total % num_blocks,
    };
    GlobalThreadPool().Run(num_blocks, [&range, collector, run_id, region_id](int64_t block_index) {
      ParallelRegionCollectorScope collector_scope(collector, run_id, region_id);
      RunParallelBlock(range, block_index);
    });
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  const int64_t wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
  const std::optional<uint64_t> wall_time_ns =
      wall_time > 0 ? std::optional<uint64_t>(static_cast<uint64_t>(wall_time)) : std::nullopt;
  const std::optional<uint64_t> process_cpu_end = ReadProcessCpuTimeNs();
  const std::optional<uint64_t> process_cpu_time_ns =
      process_cpu_start.has_value() && process_cpu_end.has_value() &&
              *process_cpu_end >= *process_cpu_start
          ? std::optional<uint64_t>(*process_cpu_end - *process_cpu_start)
          : std::nullopt;
  const HardwareCounterSample counters =
      collector->EndHardwareCounters(counter_measurement, admitted == 1);
  collector->Record(ParallelRegionEvent{
      .region_id = region_id,
      .parent_region_id = parent_region_id,
      .run_id = run_id,
      .calling_thread_id = calling_thread_id,
      .label = label,
      .location = location,
      .total_iterations = total,
      .grain_size = grain_size,
      .requested_threads = static_cast<int32_t>(max_threads),
      .admitted_threads = static_cast<int32_t>(admitted),
      .observed_threads = static_cast<int32_t>(admitted),
      .wall_time_ns = wall_time_ns,
      .process_cpu_time_ns = process_cpu_time_ns,
      .cpu_utilization =
          ComputeCpuUtilization(process_cpu_time_ns, wall_time_ns, static_cast<int32_t>(admitted)),
      .counters = counters,
      .executor_instance_id = 0,
      .nested_inline = nested_inline,
  });
}

} // namespace detail

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
