/**
 * @file sim_clock.hpp
 * @brief Optional external simulation clock for the G1 deploy stack.
 *
 * Motivation (NVlabs/GR00T-WholeBodyControl issue #177): the deploy binary
 * paces its Input/Control/Planner/CommandWriter loops and all staleness
 * checks on the OS wall clock. Against a simulator that runs slower or
 * faster than real time, the tick-indexed observation history then spans
 * the wrong amount of *simulated* time and the policy destabilizes.
 *
 * This header adds a drop-in time source that follows the simulator's clock:
 *
 *   - simclock::now()           — steady_clock-compatible; returns simulated
 *                                 time when enabled, real steady_clock time
 *                                 otherwise.
 *   - simclock::CreateLoopThread — drop-in for unitree::common::
 *                                 CreateRecurrentThreadEx; paces the loop on
 *                                 simulated time when enabled, otherwise
 *                                 delegates to the unitree implementation.
 *
 * Enabling: set SIM_CLOCK_SHM=/dev/shm/<file> in the environment. The file
 * is a 64-byte seqlock page maintained by a sidecar process (see
 * simclock_daemon.py) that subscribes to the simulator's ROS2 /clock topic
 * and records {sim_ns, mono_ns_at_receipt, d(sim)/d(wall) rate estimate}.
 * Between sidecar updates the clock extrapolates with the rate estimate;
 * if updates stop (sim paused/killed) extrapolation is capped so simulated
 * time freezes rather than running away.
 *
 * Without SIM_CLOCK_SHM everything behaves exactly as before — safe to keep
 * compiled in for real-robot deployments.
 */

#ifndef SIM_CLOCK_HPP
#define SIM_CLOCK_HPP

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <functional>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <utility>

// The loop-thread factory delegates to the unitree SDK when the sim clock is
// disabled. utils.hpp pulls this header into TUs that don't have the unitree
// include dirs (g1_deploy_shared), so that section is compiled only where the
// SDK headers resolve (the main executable).
#if defined(__has_include)
#if __has_include(<unitree/common/thread/recurrent_thread.hpp>)
#include <unitree/common/thread/recurrent_thread.hpp>
#define SIMCLOCK_HAVE_UNITREE 1
#endif
#endif

namespace simclock {

/** Shared-memory page written by the sidecar (seqlock protocol: seq is
 *  incremented to odd before writing the payload and to even after).
 *
 *  NOTE: the Python writer issues plain stores; the protocol relies on
 *  8-byte-aligned stores being atomic and program-ordered (x86-64 TSO).
 *  On aarch64 the writer would need release-ordered stores. */
struct ShmPage {
  std::atomic<uint64_t> seq;  // even = payload stable, odd = write in flight
  uint64_t sim_ns;            // simulated time at the last sidecar update
  uint64_t mono_ns;           // CLOCK_MONOTONIC at the last sidecar update
  double rate;                // estimated d(sim_time)/d(wall_time)
  uint8_t pad[64 - 4 * 8];
};
static_assert(sizeof(ShmPage) == 64, "ShmPage must stay one cache line");
static_assert(offsetof(ShmPage, sim_ns) == 8 && offsetof(ShmPage, mono_ns) == 16 &&
              offsetof(ShmPage, rate) == 24, "layout must match the Python writer");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "seqlock needs lock-free u64");

inline uint64_t real_mono_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

class State {
 public:
  static State& Instance() {
    static State s;
    return s;
  }

  bool Enabled() const { return page_ != nullptr; }

  /** Current simulated time in ns. Monotonic per thread, near-monotonic
   *  across threads (a relaxed fast-path read may be a few ns stale). */
  uint64_t NowNs() {
    uint64_t sim, mono, seq;
    double rate;
    do {
      seq = page_->seq.load(std::memory_order_acquire);
      // volatile: the page is mutated by another process; keep the compiler
      // from speculating/rematerializing these loads (seqlock retry discards
      // torn values).
      sim = *(volatile const uint64_t*)&page_->sim_ns;
      mono = *(volatile const uint64_t*)&page_->mono_ns;
      rate = *(volatile const double*)&page_->rate;
      std::atomic_thread_fence(std::memory_order_acquire);
    } while ((seq & 1) || page_->seq.load(std::memory_order_acquire) != seq);

    rate = ClampRate(rate);
    int64_t dt = int64_t(real_mono_ns()) - int64_t(mono);
    if (dt < 0) dt = 0;
    // Cap extrapolation: if the sidecar stops updating (sim paused or gone),
    // simulated time freezes instead of running open-loop on the wall clock.
    if (dt > kMaxExtrapolateWallNs) {
      dt = kMaxExtrapolateWallNs;
      // Make a frozen clock diagnosable from the binary's own log.
      if (int64_t(real_mono_ns()) - int64_t(mono) > kFrozenWarnWallNs &&
          !frozen_warned_.exchange(true)) {
        std::fprintf(stderr, "[simclock] WARNING: no sidecar update for >5s — "
                             "simulated time is FROZEN (sim paused or daemon dead)\n");
      }
    } else {
      frozen_warned_.store(false, std::memory_order_relaxed);
    }
    uint64_t t = sim + uint64_t(double(dt) * rate);

    // Never go backwards (extrapolation overshoot vs. the next real sample).
    uint64_t prev = last_ns_.load(std::memory_order_relaxed);
    while (t > prev) {
      if (last_ns_.compare_exchange_weak(prev, t, std::memory_order_relaxed))
        return t;
    }
    return prev;
  }

  /** Rate estimate for converting remaining sim-durations to wall sleeps. */
  double Rate() const {
    uint64_t seq;
    double rate;
    do {
      seq = page_->seq.load(std::memory_order_acquire);
      rate = page_->rate;
      std::atomic_thread_fence(std::memory_order_acquire);
    } while ((seq & 1) || page_->seq.load(std::memory_order_acquire) != seq);
    return ClampRate(rate);
  }

 private:
  State() {
    const char* path = std::getenv("SIM_CLOCK_SHM");
    if (path == nullptr || path[0] == '\0') return;
    // Wait for the sidecar to create + size the page (SIM_CLOCK_WAIT_S,
    // default 10s). Running on the wall clock when the user asked for sim
    // time is the exact failure this exists to prevent — fail FAST and LOUD.
    const char* wait_env = std::getenv("SIM_CLOCK_WAIT_S");
    double wait_s = wait_env ? atof(wait_env) : 10.0;
    uint64_t deadline = real_mono_ns() + uint64_t(wait_s * 1e9);
    int fd = -1;
    for (;;) {
      fd = open(path, O_RDONLY);
      if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(ShmPage)) break;
        close(fd);  // exists but not yet sized — would SIGBUS on access
        fd = -1;
      }
      if (real_mono_ns() >= deadline) {
        std::fprintf(stderr,
                     "[simclock] FATAL: SIM_CLOCK_SHM=%s not available after %.1fs "
                     "(%s) — start simclock_daemon.py first\n",
                     path, wait_s, std::strerror(errno));
        std::exit(1);
      }
      timespec ts{0, 100 * 1000 * 1000};  // 100ms
      nanosleep(&ts, nullptr);
    }
    void* mem = mmap(nullptr, sizeof(ShmPage), PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) {
      std::fprintf(stderr, "[simclock] FATAL: mmap of %s failed (%s)\n",
                   path, std::strerror(errno));
      std::exit(1);
    }
    page_ = static_cast<ShmPage*>(mem);
    std::fprintf(stderr, "[simclock] ENABLED — simulated time from %s\n", path);
  }

  static double ClampRate(double r) {
    if (!(r > kMinRate)) return kMinRate;  // also catches NaN
    if (r > kMaxRate) return kMaxRate;
    return r;
  }

  static constexpr int64_t kMaxExtrapolateWallNs = 100 * 1000 * 1000;     // 100ms
  static constexpr int64_t kFrozenWarnWallNs = 5LL * 1000 * 1000 * 1000;  // 5s
  static constexpr double kMinRate = 0.01;
  static constexpr double kMaxRate = 100.0;

  ShmPage* page_ = nullptr;
  std::atomic<uint64_t> last_ns_{0};
  std::atomic<bool> frozen_warned_{false};
};

/** steady_clock-compatible now(); simulated time when enabled. */
inline std::chrono::steady_clock::time_point now() {
  State& s = State::Instance();
  if (!s.Enabled()) return std::chrono::steady_clock::now();
  return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(s.NowNs()));
}

/**
 * Recurrent loop thread paced on simulated time. Fires `fn` every
 * `interval_us` of *simulated* microseconds using absolute deadlines, so the
 * long-run tick rate locks to the simulator regardless of jitter. Waits in
 * short real-clock chunks so rate changes and sim stalls are picked up
 * within ~2ms of wall time.
 */
class SimLoopThread {
 public:
  SimLoopThread(const std::string& name, uint64_t interval_us, std::function<void()> fn)
      : fn_(std::move(fn)), interval_ns_(interval_us * 1000ull) {
    th_ = std::thread([this, name] {
      pthread_setname_np(pthread_self(), name.substr(0, 15).c_str());
      Run();
    });
  }

  ~SimLoopThread() { Stop(); }

  void Stop() {
    quit_.store(true, std::memory_order_relaxed);
    if (th_.joinable()) th_.join();
  }

 private:
  void Run() {
    State& s = State::Instance();
    uint64_t next = s.NowNs() + interval_ns_;
    while (!quit_.load(std::memory_order_relaxed)) {
      for (;;) {
        if (quit_.load(std::memory_order_relaxed)) return;
        uint64_t now_ns = s.NowNs();
        if (now_ns >= next) break;
        uint64_t remaining_sim = next - now_ns;
        uint64_t wall = uint64_t(double(remaining_sim) / s.Rate());
        if (wall > kMaxSleepChunkNs) wall = kMaxSleepChunkNs;
        if (wall < kMinSleepNs) wall = kMinSleepNs;
        timespec ts{time_t(wall / 1000000000ull), long(wall % 1000000000ull)};
        nanosleep(&ts, nullptr);
      }
      fn_();
      next += interval_ns_;
      // If we fell behind (sim-time jump after a sidecar stall, slow
      // callback), resync rather than firing a long back-to-back catch-up
      // train — bursts of duplicate ticks corrupt the tick-indexed
      // observation history this clock exists to keep honest.
      uint64_t now_ns = s.NowNs();
      if (now_ns > next + 2 * interval_ns_) next = now_ns;
    }
  }

  static constexpr uint64_t kMaxSleepChunkNs = 2 * 1000 * 1000;  // 2ms
  static constexpr uint64_t kMinSleepNs = 50 * 1000;             // 50us

  std::function<void()> fn_;
  uint64_t interval_ns_ = 0;
  std::atomic<bool> quit_{false};
  std::thread th_;
};

#ifdef SIMCLOCK_HAVE_UNITREE

/** Holds either the unitree recurrent thread (real clock) or a SimLoopThread,
 *  presenting the Wait() shape the deploy shutdown path expects. */
class LoopThread {
 public:
  explicit LoopThread(unitree::common::ThreadPtr ut) : ut_(std::move(ut)) {}
  LoopThread(const std::string& name, uint64_t interval_us, std::function<void()> fn)
      : sim_(std::make_unique<SimLoopThread>(name, interval_us, std::move(fn))) {}

  bool Wait(int64_t microsec = 0) {
    if (ut_) return ut_->Wait(microsec);
    sim_->Stop();
    return true;
  }

 private:
  unitree::common::ThreadPtr ut_;
  std::unique_ptr<SimLoopThread> sim_;
};

using LoopThreadPtr = std::shared_ptr<LoopThread>;

/** Drop-in for unitree::common::CreateRecurrentThreadEx. */
template <typename Func, typename... Args>
LoopThreadPtr CreateLoopThread(const std::string& name, int32_t cpu_id,
                               uint64_t interval_us, Func&& func, Args&&... args) {
  std::function<void()> fn = std::bind(std::forward<Func>(func), std::forward<Args>(args)...);
  if (!State::Instance().Enabled()) {
    return std::make_shared<LoopThread>(
        unitree::common::CreateRecurrentThreadEx(name, cpu_id, interval_us, std::move(fn)));
  }
  std::fprintf(stderr, "[simclock] loop '%s' paced on simulated time (%lu us)\n",
               name.c_str(), (unsigned long)interval_us);
  return std::make_shared<LoopThread>(name, interval_us, std::move(fn));
}

#endif  // SIMCLOCK_HAVE_UNITREE

}  // namespace simclock

#endif  // SIM_CLOCK_HPP
