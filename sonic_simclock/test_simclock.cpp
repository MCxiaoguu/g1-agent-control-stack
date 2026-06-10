// Smoke test for sim_clock.hpp (no unitree dependency — tests the sim path).
// Pair with test_simclock_writer.py, which writes the shm page at a chosen rate.
//
//   SIM_CLOCK_SHM=/dev/shm/test_sim_clock ./test_simclock <expected_rate>
//
// Checks: now() monotonic under concurrent readers, now() tracks the writer's
// sim time, LoopThread tick rate locks to sim time (50 Hz sim) at any rate.
#include "sim_clock.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
  double expected_rate = argc > 1 ? atof(argv[1]) : 1.0;
  auto& s = simclock::State::Instance();
  if (!s.Enabled()) {
    fprintf(stderr, "FAIL: sim clock not enabled\n");
    return 1;
  }

  // 1. Monotonicity under 4 hammering readers for 2s wall.
  std::atomic<bool> stop{false};
  std::atomic<int> violations{0};
  std::vector<std::thread> readers;
  for (int i = 0; i < 4; i++) {
    readers.emplace_back([&] {
      uint64_t last = 0;
      while (!stop.load()) {
        uint64_t t = simclock::State::Instance().NowNs();
        if (t < last) violations.fetch_add(1);
        last = t;
      }
    });
  }

  // 2. Tick-rate lock: a 50 Hz (sim) loop for 4s wall -> expect 200*rate ticks.
  std::atomic<int> ticks{0};
  uint64_t t0 = s.NowNs();
  {
    simclock::SimLoopThread loop("test50hz", 20000 /*us*/, [&] { ticks.fetch_add(1); });
    std::this_thread::sleep_for(std::chrono::seconds(4));
    loop.Stop();
  }
  uint64_t t1 = s.NowNs();
  stop.store(true);
  for (auto& th : readers) th.join();

  double sim_elapsed = double(t1 - t0) / 1e9;
  double expected_sim = 4.0 * expected_rate;
  double tick_hz_sim = ticks.load() / sim_elapsed;

  printf("sim_elapsed=%.3fs (expect ~%.3f)  ticks=%d  tick_rate=%.2f Hz(sim)  "
         "monotonic_violations=%d\n",
         sim_elapsed, expected_sim, ticks.load(), tick_hz_sim, violations.load());

  bool ok = violations.load() == 0 &&
            sim_elapsed > 0.85 * expected_sim && sim_elapsed < 1.15 * expected_sim &&
            tick_hz_sim > 45.0 && tick_hz_sim < 55.0;
  printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
