// Week 6: Lock-free II -- a bounded MPMC queue (Vyukov) vs a mutex queue
// Compile: g++ -O2 -march=native -std=c++17 week06_mpmc.cpp -o week06 -pthread
// Run:     ./week06
//
// What this file is, and what it is NOT:
//  - It implements Dmitry Vyukov's bounded MPMC queue (per-cell sequence
//    numbers, acquire/release only, no seq_cst anywhere) and compares it
//    with (A) a mutex + condition-variable queue and (B) a single-producer
//    single-consumer ring, which is the ceiling the MPMC queue pays for.
//  - The Vyukov queue itself is NON-BLOCKING: try_push/try_pop return
//    false when the queue is full/empty. Waiting is a separate policy.
//    The blocking wrappers below spin briefly, then yield. That choice
//    matters on this 2-vCPU VM, where 4 threads oversubscribe 2 cores:
//    pure spinning would burn the core the consumer needs to make
//    progress. The queue does not decide the policy; the caller does.
//  - It measures throughput and verifies correctness (every value
//    0..N-1 delivered exactly once, checked with a per-consumer
//    "seen" array merged after the join, so the check itself adds
//    no sharing to the hot path).
//  - It does NOT prove the queue correct in general. The single-threaded
//    self-test checks FIFO order and full/empty behaviour; the
//    multi-threaded runs check no loss/duplication for the workloads
//    actually run. Correctness of the algorithm rests on the
//    acquire/release argument in the md, not on these tests alone.
//
// LIMITS, stated up front:
//  - 2 vCPU VM, no hyperthreading, 1 NUMA node. 2 producers + 2 consumers
//    oversubscribe the machine (4 threads, 2 cores), so the 2P/2C
//    numbers mix queue cost with scheduling cost. The 1P/1C numbers
//    (pinned, one thread per core) are the cleaner queue comparison.
//  - The mutex queue is unbounded (std::deque); the lock-free queues
//    are bounded at 1024 slots. A full lock-free queue makes producers
//    wait; the mutex queue grows instead. That is part of the design
//    difference being measured, not an accident: boundedness is what
//    lets the MPMC queue avoid allocation and keep its cells cache-hot.
//  - Queue cells are padded to 64 bytes. At capacity 1024 that is 64 KiB
//    of cells; padding trades memory for the absence of false sharing
//    between neighbouring cells (Week 1/Week 5 lesson, applied).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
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

static void spin_pause() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// Spin briefly, then yield: the waiting policy used by the blocking
// wrappers. Yielding matters when threads outnumber cores -- a
// spinning producer on a 2-core box can starve the very consumer
// that would drain the queue.
static void wait_step(unsigned& spins) {
    spin_pause();
    if (++spins >= 1024) {
        spins = 0;
        std::this_thread::yield();
    }
}

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------------------
// Mutex queue: std::deque + mutex + condition variable. Unbounded.
// The baseline every lock-free queue has to beat -- and the one whose
// blocking behaviour (sleep, don't spin) is actually an advantage
// when threads outnumber cores.
// ---------------------------------------------------------------------------
class MutexQueue {
public:
    void push_blocking(uint64_t v) {
        {
            std::lock_guard<std::mutex> lk(m_);
            q_.push_back(v);
        }
        cv_.notify_one();
    }
    uint64_t pop_blocking() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return !q_.empty(); });
        uint64_t v = q_.front();
        q_.pop_front();
        return v;
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<uint64_t> q_;
};

// ---------------------------------------------------------------------------
// Vyukov bounded MPMC queue.
//  - Capacity must be a power of two; the index wraps with a mask.
//  - Each cell carries a sequence number. A cell is empty when its
//    sequence equals the position that will next write to it, and
//    full (ready to read) when its sequence is one past that position.
//    After a pop, the sequence is set to position + capacity, i.e. the
//    position of the NEXT write to that cell.
//  - Producers claim a slot by CAS on the shared tail; consumers claim
//    by CAS on the shared head. The CAS is the only contended atomic
//    RMW in the whole structure. Everything else is a plain
//    acquire/release on one cell's sequence number, which only the
//    claiming thread and the next reader/writer of that cell touch.
//  - The data write happens BEFORE the sequence store (release), and
//    the data read happens AFTER the sequence load (acquire). That
//    pair is exactly Week 5's message-passing pattern, per cell.
// ---------------------------------------------------------------------------
class VyukovQueue {
public:
    static constexpr std::size_t kCapacity = 1024;

    VyukovQueue() : mask_(kCapacity - 1) {
        static_assert((kCapacity & (kCapacity - 1)) == 0,
                      "capacity must be a power of two");
        buffer_ = new Cell[kCapacity];
        for (std::size_t i = 0; i < kCapacity; ++i)
            buffer_[i].seq.store(i, std::memory_order_relaxed);
    }
    ~VyukovQueue() { delete[] buffer_; }
    VyukovQueue(const VyukovQueue&) = delete;
    VyukovQueue& operator=(const VyukovQueue&) = delete;

    bool try_push(uint64_t v) {
        std::size_t pos = tail_.load(std::memory_order_relaxed);
        for (;;) {
            Cell* c = &buffer_[pos & mask_];
            std::size_t seq = c->seq.load(std::memory_order_acquire);
            std::intptr_t dif =
                static_cast<std::intptr_t>(seq - pos);
            if (dif == 0) {
                if (tail_.compare_exchange_weak(pos, pos + 1,
                                                std::memory_order_relaxed))
                    break;
            } else if (dif < 0) {
                return false;  // full
            } else {
                pos = tail_.load(std::memory_order_relaxed);
            }
        }
        Cell* c = &buffer_[pos & mask_];
        c->data = v;
        c->seq.store(pos + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(uint64_t& out) {
        std::size_t pos = head_.load(std::memory_order_relaxed);
        for (;;) {
            Cell* c = &buffer_[pos & mask_];
            std::size_t seq = c->seq.load(std::memory_order_acquire);
            std::intptr_t dif =
                static_cast<std::intptr_t>(seq - (pos + 1));
            if (dif == 0) {
                if (head_.compare_exchange_weak(pos, pos + 1,
                                                std::memory_order_relaxed))
                    break;
            } else if (dif < 0) {
                return false;  // empty
            } else {
                pos = head_.load(std::memory_order_relaxed);
            }
        }
        Cell* c = &buffer_[pos & mask_];
        out = c->data;
        c->seq.store(pos + mask_ + 1, std::memory_order_release);
        return true;
    }

    void push_blocking(uint64_t v) {
        unsigned spins = 0;
        while (!try_push(v)) wait_step(spins);
    }
    uint64_t pop_blocking() {
        uint64_t v = 0;
        unsigned spins = 0;
        while (!try_pop(v)) wait_step(spins);
        return v;
    }

private:
    struct alignas(64) Cell {
        std::atomic<std::size_t> seq{0};
        uint64_t data = 0;
    };
    const std::size_t mask_;
    Cell* buffer_ = nullptr;
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
};

// ---------------------------------------------------------------------------
// SPSC ring: one producer, one consumer. No CAS at all. The producer
// owns tail_, the consumer owns head_ (each padded to its own cache
// line, because both are written in the hot loop -- Week 5, Part B).
// Only the per-cell sequence numbers are shared, and only through
// the same acquire/release handoff as above. This is the ceiling:
// whatever the MPMC queue costs over this is the price of
// multi-producer/multi-consumer CAS contention.
// ---------------------------------------------------------------------------
class SpscRing {
public:
    static constexpr std::size_t kCapacity = 1024;

    SpscRing() : mask_(kCapacity - 1) {
        static_assert((kCapacity & (kCapacity - 1)) == 0,
                      "capacity must be a power of two");
        buffer_ = new Cell[kCapacity];
        for (std::size_t i = 0; i < kCapacity; ++i)
            buffer_[i].seq.store(i, std::memory_order_relaxed);
    }
    ~SpscRing() { delete[] buffer_; }
    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    bool try_push(uint64_t v) {
        Cell* c = &buffer_[tail_ & mask_];
        if (c->seq.load(std::memory_order_acquire) != tail_) return false;
        c->data = v;
        c->seq.store(tail_ + 1, std::memory_order_release);
        ++tail_;
        return true;
    }
    bool try_pop(uint64_t& out) {
        Cell* c = &buffer_[head_ & mask_];
        if (c->seq.load(std::memory_order_acquire) != head_ + 1)
            return false;
        out = c->data;
        c->seq.store(head_ + mask_ + 1, std::memory_order_release);
        ++head_;
        return true;
    }
    void push_blocking(uint64_t v) {
        unsigned spins = 0;
        while (!try_push(v)) wait_step(spins);
    }
    uint64_t pop_blocking() {
        uint64_t v = 0;
        unsigned spins = 0;
        while (!try_pop(v)) wait_step(spins);
        return v;
    }

private:
    struct alignas(64) Cell {
        std::atomic<std::size_t> seq{0};
        uint64_t data = 0;
    };
    const std::size_t mask_;
    Cell* buffer_ = nullptr;
    alignas(64) std::size_t tail_ = 0;  // producer only
    alignas(64) std::size_t head_ = 0;  // consumer only
};

// ---------------------------------------------------------------------------
// Self-test (single-threaded): FIFO order, full/empty behaviour.
// Run before any benchmark, so a broken queue cannot produce
// plausible-looking throughput numbers.
// ---------------------------------------------------------------------------
static bool self_test() {
    VyukovQueue q;
    uint64_t v = 0;
    if (q.try_pop(v)) return false;  // empty queue must refuse
    for (std::size_t i = 0; i < VyukovQueue::kCapacity; ++i)
        if (!q.try_push(1000 + i)) return false;
    if (q.try_push(9999)) return false;  // full queue must refuse
    for (std::size_t i = 0; i < VyukovQueue::kCapacity; ++i) {
        if (!q.try_pop(v) || v != 1000 + i) return false;
    }
    if (q.try_pop(v)) return false;
    // Wrap-around: run two more full cycles through the same cells.
    for (int cycle = 0; cycle < 2; ++cycle)
        for (std::size_t i = 0; i < VyukovQueue::kCapacity; ++i) {
            if (!q.try_push(i)) return false;
            if (!q.try_pop(v) || v != i) return false;
        }
    SpscRing s;
    if (s.try_pop(v)) return false;
    for (std::size_t i = 0; i < SpscRing::kCapacity; ++i)
        if (!s.try_push(i)) return false;
    if (s.try_push(1)) return false;
    for (std::size_t i = 0; i < SpscRing::kCapacity; ++i)
        if (!s.try_pop(v) || v != i) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Benchmark harness. Producers emit disjoint ranges of 0..N-1.
// Each consumer keeps a private "seen" array and a private sum, so
// the correctness check adds no sharing to the hot path. After the
// join, the seen arrays are OR-ed: every value must appear exactly
// once, which also catches a duplicate (it would leave some value
// unseen) without an atomic per item.
// ---------------------------------------------------------------------------
struct Outcome {
    double ms = 0;
    bool ok = false;
};

template <typename Queue>
static Outcome run_mpmc(Queue& q, int nprod, int ncons, std::size_t total,
                        bool pin) {
    const std::size_t per_prod = total / static_cast<std::size_t>(nprod);
    const std::size_t per_cons = total / static_cast<std::size_t>(ncons);
    std::vector<std::vector<unsigned char>> seen(
        static_cast<std::size_t>(ncons),
        std::vector<unsigned char>(total, 0));
    std::vector<uint64_t> sums(static_cast<std::size_t>(ncons), 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (int p = 0; p < nprod; ++p) {
        threads.emplace_back([&, p] {
            if (pin) pin_thread(p % 2);
            const std::size_t base =
                static_cast<std::size_t>(p) * per_prod;
            for (std::size_t i = 0; i < per_prod; ++i)
                q.push_blocking(base + i);
        });
    }
    for (int c = 0; c < ncons; ++c) {
        threads.emplace_back([&, c] {
            if (pin) pin_thread(c % 2);
            uint64_t sum = 0;
            for (std::size_t i = 0; i < per_cons; ++i) {
                uint64_t v = q.pop_blocking();
                seen[static_cast<std::size_t>(c)][v] = 1;
                sum += v;
            }
            sums[static_cast<std::size_t>(c)] = sum;
        });
    }
    for (auto& t : threads) t.join();
    auto t1 = std::chrono::steady_clock::now();
    uint64_t sum = 0;
    for (uint64_t s : sums) sum += s;
    const uint64_t expected_sum =
        static_cast<uint64_t>(total) * (static_cast<uint64_t>(total) - 1) / 2;
    bool ok = (sum == expected_sum);
    for (std::size_t i = 0; i < total && ok; ++i) {
        bool any = false;
        for (int c = 0; c < ncons; ++c)
            any = any || seen[static_cast<std::size_t>(c)][i];
        ok = any;
    }
    Outcome o;
    o.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    o.ok = ok;
    return o;
}

// 1P/1C through a queue type that exposes push_blocking/pop_blocking.
template <typename Queue>
static Outcome run_1p1c(Queue& q, std::size_t total) {
    std::vector<unsigned char> seen(total, 0);
    uint64_t sum = 0;
    auto t0 = std::chrono::steady_clock::now();
    std::thread prod([&] {
        pin_thread(0);
        for (std::size_t i = 0; i < total; ++i) q.push_blocking(i);
    });
    std::thread cons([&] {
        pin_thread(1);
        for (std::size_t i = 0; i < total; ++i) {
            uint64_t v = q.pop_blocking();
            seen[v] = 1;
            sum += v;
        }
    });
    prod.join();
    cons.join();
    auto t1 = std::chrono::steady_clock::now();
    const uint64_t expected_sum =
        static_cast<uint64_t>(total) * (static_cast<uint64_t>(total) - 1) / 2;
    bool ok = (sum == expected_sum);
    for (std::size_t i = 0; i < total && ok; ++i) ok = seen[i] != 0;
    Outcome o;
    o.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    o.ok = ok;
    return o;
}

static void report(const char* label, const std::vector<Outcome>& runs,
                   std::size_t total) {
    std::vector<double> ms;
    bool all_ok = true;
    for (const auto& o : runs) {
        ms.push_back(o.ms);
        all_ok = all_ok && o.ok;
    }
    double med = median_ms(ms);
    double mops = static_cast<double>(total) / (med / 1000.0) / 1e6;
    std::printf("  %-38s median %8.1f ms  %5.2f M msgs/s  (runs:",
                label, med, mops);
    for (double x : ms) std::printf(" %.1f", x);
    std::printf(")  correctness: %s\n", all_ok ? "OK" : "FAILED");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("self-test: %s\n", self_test() ? "PASS" : "FAIL");
    if (!self_test()) return 1;

    const std::size_t kN = 1000000;

    std::printf("\n== Part A: 2 producers x 2 consumers, 1,000,000 msgs, "
                "no pinning (4 threads on 2 cores) ==\n");
    {
        std::vector<Outcome> mtx, mpmc;
        for (int r = 0; r < 3; ++r) {
            MutexQueue q;
            mtx.push_back(run_mpmc(q, 2, 2, kN, false));
        }
        for (int r = 0; r < 3; ++r) {
            VyukovQueue q;
            mpmc.push_back(run_mpmc(q, 2, 2, kN, false));
        }
        report("mutex + condvar queue (unbounded)", mtx, kN);
        report("Vyukov MPMC, cap 1024 (spin+yield)", mpmc, kN);
    }

    std::printf("\n== Part B: 1 producer x 1 consumer, 1,000,000 msgs, "
                "pinned CPU 0 / CPU 1 ==\n");
    {
        std::vector<Outcome> mtx, mpmc, spsc;
        for (int r = 0; r < 3; ++r) {
            MutexQueue q;
            mtx.push_back(run_1p1c(q, kN));
        }
        for (int r = 0; r < 3; ++r) {
            VyukovQueue q;
            mpmc.push_back(run_1p1c(q, kN));
        }
        for (int r = 0; r < 3; ++r) {
            SpscRing q;
            spsc.push_back(run_1p1c(q, kN));
        }
        report("mutex + condvar queue (unbounded)", mtx, kN);
        report("Vyukov MPMC, cap 1024 (spin+yield)", mpmc, kN);
        report("SPSC ring, cap 1024 (no CAS)", spsc, kN);
    }

    std::printf("\n== Part C: raw non-blocking behaviour, single thread ==\n");
    std::printf("  (How long does one try_push/try_pop pair cost when the\n"
                "   queue never blocks? 10M pairs, queue kept near-empty.)\n");
    {
        // Keep the queue near-empty so neither try_push nor try_pop
        // ever returns false: this measures the uncontended fast path.
        VyukovQueue q;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10000000; ++i) {
            if (!q.try_push(static_cast<uint64_t>(i))) {
                std::printf("  !! unexpected full\n");
                break;
            }
            uint64_t v = 0;
            if (!q.try_pop(v) || v != static_cast<uint64_t>(i)) {
                std::printf("  !! unexpected empty/mismatch\n");
                break;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                    10000000.0;
        std::printf("  Vyukov try_push+try_pop, uncontended: %.1f ns/pair\n",
                    ns);
    }
    return 0;
}
