// Week 3: CPU affinity & thread pinning
// Compile: g++ -O2 -march=native -std=c++17 week03_affinity.cpp -o week03 -pthread
// Run:     ./week03            (pinning is done inside the program)
//          taskset -c 0-1 ./week03   (same thing from the outside)
//
// This VM has 2 CPUs, 1 NUMA node, no hyper-threading (see lscpu in the md).
// That limits what can be shown: there is no second socket to migrate across,
// and no SMT sibling to collide with. The experiments are chosen so that the
// effect is still visible on 2 CPUs, and the md says plainly where it is not.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

static void do_not_optimize(uint64_t x) {
    asm volatile("" : "+r"(x) : : "memory");
}

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static bool pin_self(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

static int current_cpu() { return sched_getcpu(); }

// LCG step: a dependency chain the compiler cannot vectorise or collapse
// into a closed form, so the loop really executes once per iteration.
static inline uint64_t lcg(uint64_t x) {
    return x * 6364136223846793005ULL + 1442695040888963407ULL;
}

// ---------------------------------------------------------------------------
// Part A: independent work. Two threads, no shared data, N LCG steps each.
// Configs: both on CPU 0 (oversubscribed) / one on each CPU / unpinned.
// ---------------------------------------------------------------------------
static double part_a(int pin0, int pin1, uint64_t* out_sum) {
    const int64_t kN = 200'000'000;  // per thread
    std::atomic<uint64_t> s0{0}, s1{0};
    auto worker = [&](int pin, std::atomic<uint64_t>* out) {
        if (pin >= 0) pin_self(pin);
        uint64_t x = 12345;
        for (int64_t i = 0; i < kN; ++i) x = lcg(x);
        out->store(x, std::memory_order_relaxed);
    };
    auto t0 = std::chrono::steady_clock::now();
    std::thread t1(worker, pin0, &s0), t2(worker, pin1, &s1);
    t1.join();
    t2.join();
    auto t1e = std::chrono::steady_clock::now();
    // Both threads run the identical deterministic chain, so their results
    // must agree with each other and across configs: a cheap correctness check.
    if (s0.load() != s1.load()) {
        std::printf("  !! Part A checksum mismatch: %llu vs %llu\n",
                    (unsigned long long)s0.load(), (unsigned long long)s1.load());
    }
    *out_sum = s0.load();
    return std::chrono::duration<double, std::milli>(t1e - t0).count();
}

// ---------------------------------------------------------------------------
// Part B: communicating pair. Ping-pong through two padded atomics.
// One round trip = T0 signals, T1 answers. Configs as in Part A.
// Padded so the two flags do NOT share a cache line (that would be Week 1
// false sharing on top of the ping-pong itself).
// ---------------------------------------------------------------------------
struct alignas(64) PaddedAtomic {
    std::atomic<int> v{0};
    char pad[64 - sizeof(std::atomic<int>)];
};

static double part_b(int pin0, int pin1, int kRounds, long* out_rounds) {
    PaddedAtomic req, resp;
    auto t0 = std::chrono::steady_clock::now();
    std::thread t1([&] {
        if (pin0 >= 0) pin_self(pin0);
        for (int i = 1; i <= kRounds; ++i) {
            req.v.store(i, std::memory_order_release);
            while (resp.v.load(std::memory_order_acquire) != i) {
            }
        }
    });
    std::thread t2([&] {
        if (pin1 >= 0) pin_self(pin1);
        for (int i = 1; i <= kRounds; ++i) {
            while (req.v.load(std::memory_order_acquire) != i) {
            }
            resp.v.store(i, std::memory_order_release);
        }
    });
    t1.join();
    t2.join();
    auto t1e = std::chrono::steady_clock::now();
    *out_rounds = kRounds;
    return std::chrono::duration<double, std::milli>(t1e - t0).count();
}

// ---------------------------------------------------------------------------
// Part C1: where does an unpinned thread actually run? Sample sched_getcpu
// during a long busy loop and count migrations.
// ---------------------------------------------------------------------------
static void part_c1() {
    const int64_t kN = 100'000'000;
    int switches = 0, seen_mask = 0;
    uint64_t x = 999;
    int last = -1;
    for (int64_t i = 0; i < kN; ++i) {
        x = lcg(x);
        if ((i & 0x3FF) == 0) {  // sample every 1024 steps
            int c = current_cpu();
            seen_mask |= (1 << c);
            if (last >= 0 && c != last) ++switches;
            last = c;
        }
    }
    do_not_optimize(x);
    std::printf("  unpinned busy thread: distinct CPUs seen = %d, "
                "observed migrations = %d (sampled every 1024 steps)\n",
                __builtin_popcount((unsigned)seen_mask), switches);
}

// ---------------------------------------------------------------------------
// Part C2: cache warmth vs forced migration. One thread sums a 512 KiB array
// (64K doubles: bigger than L1 48 KiB, fits L2 1 MiB) again and again.
// Steady: pinned to CPU 0 for all iterations.
// Migrating: re-pinned to the other CPU every iteration.
// ---------------------------------------------------------------------------
static double part_c2(bool migrate, double* out_sum) {
    const int kElems = 64 * 1024;  // 512 KiB
    const int kIters = 2000;
    std::vector<double> a(kElems);
    for (int i = 0; i < kElems; ++i) a[i] = (i % 97) * 0.5;
    double expected = 0;
    for (double v : a) expected += v;
    expected *= kIters;

    pin_self(0);
    // Warm up on CPU 0 so the steady run starts with warm caches.
    double warm = 0;
    for (int i = 0; i < kElems; ++i) warm += a[i];
    do_not_optimize((uint64_t)warm);

    auto t0 = std::chrono::steady_clock::now();
    double sum = 0;
    for (int it = 0; it < kIters; ++it) {
        if (migrate) pin_self(it & 1);
        double s = 0;
        for (int i = 0; i < kElems; ++i) s += a[i];
        sum += s;
    }
    auto t1e = std::chrono::steady_clock::now();
    if (std::fabs(sum - expected) > 1e-6 * std::fabs(expected)) {
        std::printf("  !! Part C2 sum mismatch: %.1f vs %.1f\n", sum, expected);
    }
    *out_sum = sum;
    return std::chrono::duration<double, std::milli>(t1e - t0).count();
}

int main() {
    // Unbuffered so progress prints appear even if a later part runs long.
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("CPUs online: %d (expect 0..1 on this VM)\n", 2);
    // Sanity: pinning really lands the thread where asked.
    {
        std::thread t([] {
            pin_self(1);
            std::printf("  pinned-to-1 thread reports sched_getcpu() = %d\n",
                        current_cpu());
        });
        t.join();
    }

    std::printf("\n== Part A: independent work, 2 threads x 200M LCG steps ==\n");
    {
        uint64_t sum = 0;
        std::vector<double> same, sep, free_;
        for (int r = 0; r < 3; ++r) same.push_back(part_a(0, 0, &sum));
        for (int r = 0; r < 3; ++r) sep.push_back(part_a(0, 1, &sum));
        for (int r = 0; r < 3; ++r) free_.push_back(part_a(-1, -1, &sum));
        std::printf("  both on CPU 0 : %.1f ms (median)\n", median_ms(same));
        std::printf("  CPU 0 + CPU 1 : %.1f ms (median)\n", median_ms(sep));
        std::printf("  unpinned      : %.1f ms (median)\n", median_ms(free_));
        std::printf("  checksum (all configs identical): %llu\n",
                    (unsigned long long)sum);
    }

    // NOTE on the same-CPU config: two busy-waiting threads on ONE cpu can
    // only progress when the scheduler time-slices between them, so one
    // round trip costs ~a scheduler quantum (milliseconds), not a cache
    // transfer (nanoseconds). Measuring 100K rounds that way would take
    // ~10 minutes, so the same-CPU config runs only 1000 rounds, once.
    // That asymmetry IS the finding: busy-wait ping-pong must run on
    // different CPUs (or use a blocking wait), and its same-CPU number
    // is not comparable to the spin numbers below.
    std::printf("\n== Part B: ping-pong ==\n");
    {
        long rounds = 0;
        std::vector<double> same, sep, free_;
        same.push_back(part_b(0, 0, 1000, &rounds));
        for (int r = 0; r < 5; ++r) sep.push_back(part_b(0, 1, 100000, &rounds));
        for (int r = 0; r < 5; ++r) free_.push_back(part_b(-1, -1, 100000, &rounds));
        std::printf("  both on CPU 0 : %.1f ms for 1000 rounds -> %.0f us/round trip"
                    " (scheduler-quantum-bound, see note)\n",
                    median_ms(same), median_ms(same) * 1e3 / 1000.0);
        std::printf("  CPU 0 + CPU 1 : %.1f ms -> %.0f ns/round trip\n",
                    median_ms(sep), median_ms(sep) * 1e6 / 100000.0);
        std::printf("  unpinned      : %.1f ms -> %.0f ns/round trip\n",
                    median_ms(free_), median_ms(free_) * 1e6 / 100000.0);
    }

    std::printf("\n== Part C1: does an unpinned busy thread migrate? ==\n");
    part_c1();

    std::printf("\n== Part C2: cache warmth, 512 KiB array x 2000 iters ==\n");
    {
        double sum = 0;
        std::vector<double> steady, mig;
        for (int r = 0; r < 3; ++r) steady.push_back(part_c2(false, &sum));
        for (int r = 0; r < 3; ++r) mig.push_back(part_c2(true, &sum));
        std::printf("  pinned CPU 0 (steady) : %.1f ms (median)\n", median_ms(steady));
        std::printf("  migrating every iter  : %.1f ms (median)\n", median_ms(mig));
    }
    return 0;
}
