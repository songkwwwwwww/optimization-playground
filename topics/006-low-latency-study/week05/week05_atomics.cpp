// Week 5: Lock-free I -- atomics and memory order
// Compile: g++ -O2 -march=native -std=c++17 week05_atomics.cpp -o week05 -pthread
// Run:     ./week05
//
// What this file is, and what it is NOT:
//  - It measures (A) a contended shared counter under a mutex vs atomics,
//    (B) two threads incrementing their OWN counters placed on the same
//    cache line vs on separate cache lines, and (C) the latency of one
//    flag handoff between two pinned threads under seq_cst / acquire-release
//    / relaxed ordering.
//  - It does NOT demonstrate a relaxed-ordering bug. On x86-64, loads and
//    stores are already strongly ordered, so a missing acquire/release pair
//    usually "works" here and still fails on ARM -- or under a compiler
//    reordering. A test that passes on this VM proves nothing about
//    correctness; the ordering rules in the md are the contract, not the
//    benchmark. Part C therefore compares latency only, never correctness.
//  - Threads are pinned to CPU 0 / CPU 1 (Week 3's lesson) so a migration
//    does not pollute the numbers. Pinning is best-effort: if it fails the
//    benchmark still runs and prints a warning.
//
// LIMITS, stated up front:
//  - 2 vCPU VM, no hyperthreading, 1 NUMA node: SMT/NUMA effects are not
//    measurable here (same caveat as Week 3).
//  - Part A uses only 2 threads. Contention grows with thread count; do
//    not extrapolate these ratios to 32 threads.
//  - Part C's spin loops burn a full core while waiting. That is the
//    point of the measurement (handoff latency), not a recommendation:
//    spinning is only right when the wait is shorter than a context switch.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

static void pin_thread(int cpu) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        std::printf("  (warning: could not pin a thread to CPU %d)\n", cpu);
    }
#else
    (void)cpu;
#endif
}

static void do_not_optimize(uint64_t x) {
    asm volatile("" : "+r"(x) : : "memory");
}

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void report(const char* label, const std::vector<double>& runs) {
    std::printf("  %-42s median %8.1f ms  (runs:", label, median_ms(runs));
    for (double x : runs) std::printf(" %.1f", x);
    std::printf(")\n");
}

// ---------------------------------------------------------------------------
// Part A: one shared counter, 2 threads x N increments each.
//  kind 0: std::mutex + plain counter
//  kind 1: atomic fetch_add, memory_order_relaxed
//  kind 2: atomic fetch_add, memory_order_seq_cst
//  kind 3: no sharing at all -- each thread counts locally, one add at join
// ---------------------------------------------------------------------------
static double part_a(int kind) {
    const int kN = 10000000;  // per thread
    uint64_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (kind == 0) {
        std::mutex m;
        uint64_t counter = 0;
        std::thread t0w([&]() {
            pin_thread(0);
            for (int i = 0; i < kN; ++i) {
                std::lock_guard<std::mutex> lk(m);
                ++counter;
            }
        });
        std::thread t1w([&]() {
            pin_thread(1);
            for (int i = 0; i < kN; ++i) {
                std::lock_guard<std::mutex> lk(m);
                ++counter;
            }
        });
        t0w.join();
        t1w.join();
        total = counter;
    } else if (kind == 1 || kind == 2) {
        std::atomic<uint64_t> counter{0};
        std::memory_order ord = (kind == 1) ? std::memory_order_relaxed
                                            : std::memory_order_seq_cst;
        std::thread t0w([&]() {
            pin_thread(0);
            for (int i = 0; i < kN; ++i) counter.fetch_add(1, ord);
        });
        std::thread t1w([&]() {
            pin_thread(1);
            for (int i = 0; i < kN; ++i) counter.fetch_add(1, ord);
        });
        t0w.join();
        t1w.join();
        total = counter.load(std::memory_order_relaxed);
    } else {
        // Each thread counts locally; the results are joined back through
        // separate variables, so no shared state is touched in the loop.
        // The per-iteration barrier below is essential: without it the
        // compiler collapses the whole loop into a single addition
        // (the first prototype measured 0.1 ms for 20M "increments" --
        // a compiler artefact, not a loop cost). The atomic variants
        // cannot be collapsed: every fetch_add is observable to the
        // other thread. The barrier itself costs ~nothing; it only
        // forces the loop to actually execute.
        uint64_t r0 = 0, r1 = 0;
        std::thread a([&]() {
            pin_thread(0);
            uint64_t local = 0;
            for (int i = 0; i < kN; ++i) {
                ++local;
                do_not_optimize(local);
            }
            r0 = local;
        });
        std::thread b([&]() {
            pin_thread(1);
            uint64_t local = 0;
            for (int i = 0; i < kN; ++i) {
                ++local;
                do_not_optimize(local);
            }
            r1 = local;
        });
        a.join();
        b.join();
        total = r0 + r1;
    }
    auto t1 = std::chrono::steady_clock::now();
    const uint64_t expected = 2ULL * static_cast<uint64_t>(kN);
    if (total != expected) {
        std::printf("  !! Part A checksum mismatch (kind %d): %llu vs %llu\n",
                    kind, (unsigned long long)total,
                    (unsigned long long)expected);
    }
    do_not_optimize(total);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------------------------------------------------------------------
// Part B: each thread increments ONLY its own counter, N times.
//  kind 0: the two atomics sit next to each other (same cache line).
//  kind 1: each atomic gets its own 64-byte cache line (alignas(64)).
// If atomics "fixed" sharing, kind 0 would be fast. It is not: the line
// still bounces between cores on every increment, exactly like Week 1's
// false sharing -- because the sharing is in the cache line, not in the
// type. (The padded struct is 128 bytes; the two counters never share.)
// ---------------------------------------------------------------------------
struct SharedPair {
    std::atomic<uint64_t> a{0};
    std::atomic<uint64_t> b{0};
};
struct PaddedPair {
    alignas(64) std::atomic<uint64_t> a{0};
    alignas(64) std::atomic<uint64_t> b{0};
};
static_assert(sizeof(PaddedPair) == 128, "padded counters must not share a line");

static double part_b(int kind) {
    const int kN = 20000000;  // per thread
    uint64_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (kind == 0) {
        SharedPair p;
        std::thread t0w([&]() {
            pin_thread(0);
            for (int i = 0; i < kN; ++i)
                p.a.fetch_add(1, std::memory_order_relaxed);
        });
        std::thread t1w([&]() {
            pin_thread(1);
            for (int i = 0; i < kN; ++i)
                p.b.fetch_add(1, std::memory_order_relaxed);
        });
        t0w.join();
        t1w.join();
        total = p.a.load(std::memory_order_relaxed) +
                p.b.load(std::memory_order_relaxed);
    } else {
        PaddedPair p;
        std::thread t0w([&]() {
            pin_thread(0);
            for (int i = 0; i < kN; ++i)
                p.a.fetch_add(1, std::memory_order_relaxed);
        });
        std::thread t1w([&]() {
            pin_thread(1);
            for (int i = 0; i < kN; ++i)
                p.b.fetch_add(1, std::memory_order_relaxed);
        });
        t0w.join();
        t1w.join();
        total = p.a.load(std::memory_order_relaxed) +
                p.b.load(std::memory_order_relaxed);
    }
    auto t1 = std::chrono::steady_clock::now();
    const uint64_t expected = 2ULL * static_cast<uint64_t>(kN);
    if (total != expected) {
        std::printf("  !! Part B checksum mismatch (kind %d): %llu vs %llu\n",
                    kind, (unsigned long long)total,
                    (unsigned long long)expected);
    }
    do_not_optimize(total);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------------------------------------------------------------------
// Part C: one flag handoff, ping-ponged N times, timed as ns per round trip.
//  Kind 0: seq_cst stores / loads
//  Kind 1: release stores / acquire loads
//  Kind 2: relaxed stores / loads
// The initiator stores a sequence number, the responder spins until it
// sees it and stores the same number back. One round trip = 2 handoffs.
// NOTE: Kind 2 is NOT a correctness recommendation. It is measured only
// to show that on x86-64 the latency difference is small -- which is
// exactly why relaxed bugs survive testing on x86 and bite on ARM.
// ---------------------------------------------------------------------------
template <int Kind>
static std::memory_order store_ord() {
    if constexpr (Kind == 0) return std::memory_order_seq_cst;
    if constexpr (Kind == 1) return std::memory_order_release;
    return std::memory_order_relaxed;
}
template <int Kind>
static std::memory_order load_ord() {
    if constexpr (Kind == 0) return std::memory_order_seq_cst;
    if constexpr (Kind == 1) return std::memory_order_acquire;
    return std::memory_order_relaxed;
}

template <int Kind>
static double part_c_core(int kRounds) {
    std::atomic<int> ping{0};
    std::atomic<int> pong{0};
    auto t0 = std::chrono::steady_clock::now();
    std::thread responder([&]() {
        pin_thread(1);
        for (int i = 1; i <= kRounds; ++i) {
            while (ping.load(load_ord<Kind>()) != i) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
            pong.store(i, store_ord<Kind>());
        }
    });
    pin_thread(0);
    for (int i = 1; i <= kRounds; ++i) {
        ping.store(i, store_ord<Kind>());
        while (pong.load(load_ord<Kind>()) != i) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
    responder.join();
    auto t1 = std::chrono::steady_clock::now();
    if (ping.load() != kRounds || pong.load() != kRounds) {
        std::printf("  !! Part C sequence mismatch (kind %d)\n", Kind);
    }
    double ns_total =
        std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns_total / kRounds;  // ns per round trip
}

template <int Kind>
static double part_c_run() {
    // Warmup first: the first ping-pong after thread creation measured
    // 3-4x slower than later ones (thread start, first cache-line
    // transfers). Without a warmup the median of 5 is dominated by
    // startup, not by handoff latency. The warmup is untimed and discarded.
    (void)part_c_core<Kind>(20000);
    return part_c_core<Kind>(200000);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::printf("== Part A: shared counter, 2 threads x 10,000,000 increments (3 runs) ==\n");
    {
        std::vector<double> mtx, rel, seq, local;
        for (int r = 0; r < 3; ++r) mtx.push_back(part_a(0));
        for (int r = 0; r < 3; ++r) rel.push_back(part_a(1));
        for (int r = 0; r < 3; ++r) seq.push_back(part_a(2));
        for (int r = 0; r < 3; ++r) local.push_back(part_a(3));
        report("mutex + plain counter", mtx);
        report("atomic fetch_add relaxed", rel);
        report("atomic fetch_add seq_cst", seq);
        report("thread-local, no sharing", local);
    }

    std::printf("\n== Part B: own counter per thread, 2 x 20,000,000 increments (3 runs) ==\n");
    {
        std::vector<double> shared, padded;
        for (int r = 0; r < 3; ++r) shared.push_back(part_b(0));
        for (int r = 0; r < 3; ++r) padded.push_back(part_b(1));
        report("same cache line (false sharing)", shared);
        report("separate cache lines (alignas 64)", padded);
    }

    std::printf("\n== Part C: flag ping-pong, 200,000 round trips (5 runs, ns/round trip) ==\n");
    {
        std::vector<double> seq, acq, rel;
        for (int r = 0; r < 5; ++r) seq.push_back(part_c_run<0>());
        for (int r = 0; r < 5; ++r) acq.push_back(part_c_run<1>());
        for (int r = 0; r < 5; ++r) rel.push_back(part_c_run<2>());
        auto show = [](const char* label, const std::vector<double>& v) {
            std::vector<double> s = v;
            std::sort(s.begin(), s.end());
            std::printf("  %-42s median %8.1f ns  (runs:", label, s[s.size() / 2]);
            for (double x : v) std::printf(" %.0f", x);
            std::printf(")\n");
        };
        show("seq_cst", seq);
        show("acquire/release", acq);
        show("relaxed (latency only, NOT safe)", rel);
    }
    return 0;
}
