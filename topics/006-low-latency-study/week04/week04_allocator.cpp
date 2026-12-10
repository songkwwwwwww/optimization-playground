// Week 4: Custom memory allocators -- pool and arena
// Compile: g++ -O2 -march=native -std=c++17 week04_allocator.cpp -o week04
// Run:     ./week04
//
// Baseline is plain new/delete (which goes through glibc malloc). The pool
// and the arena below allocate from large chunks they own, so the hot path
// never touches the general-purpose allocator at all.
//
// LIMITS, stated up front, not buried:
//  - Single-threaded benchmarks. A pool shared across threads would need a
//    lock or one pool per thread; that cost is NOT measured here.
//  - Order is a trivial 64-byte type, so "no destructor call" costs nothing
//    here. For a non-trivial type the pool/arena user must destroy objects
//    explicitly before freeing/resetting -- see the notes in the md.
//  - The arena never frees a single object: memory is reclaimed only by
//    reset() (all at once) or by destroying the arena. Using it for objects
//    with different lifetimes is a bug, not an optimisation.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

// 64-byte order-like object: one cache line, the same size class a matching
// engine or market-data handler allocates millions of per second.
struct Order {
    uint64_t id;
    double price;
    int32_t qty;
    int32_t side;
    char sym[16];
    char pad[24];
};
static_assert(sizeof(Order) == 64, "Order must be exactly one cache line");

static void do_not_optimize(uint64_t x) {
    asm volatile("" : "+r"(x) : : "memory");
}

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------------------
// Pool: fixed-size free list over large chunks.
//  alloc: pop the free list, or carve the next slot from the current chunk.
//  dealloc: push the slot back onto the free list (the next-pointer lives
//           inside the freed slot itself, so the object must be at least
//           sizeof(void*) bytes and must not be read after freeing).
//  Individual objects CAN be freed, in any order. Chunks are returned only
//  when the whole pool is destroyed.
// ---------------------------------------------------------------------------
class Pool {
public:
    Pool() = default;
    static constexpr size_t kChunkObjects = 8192;

    void* alloc() {
        if (free_ != nullptr) {
            Node* n = free_;
            free_ = free_->next;
            return n;
        }
        if (cur_ + sizeof(Order) > end_) {
            void* c = ::operator new(kChunkObjects * sizeof(Order));
            chunks_.push_back(c);
            cur_ = static_cast<char*>(c);
            end_ = cur_ + kChunkObjects * sizeof(Order);
        }
        void* p = cur_;
        cur_ += sizeof(Order);
        return p;
    }

    void dealloc(void* p) {
        Node* n = static_cast<Node*>(p);
        n->next = free_;
        free_ = n;
    }

    ~Pool() {
        for (void* c : chunks_) ::operator delete(c);
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

private:
    struct Node {
        Node* next;
    };
    std::vector<void*> chunks_;
    Node* free_ = nullptr;
    char* cur_ = nullptr;
    char* end_ = nullptr;
};

// ---------------------------------------------------------------------------
// Arena (bump allocator): allocation is one pointer addition.
//  alloc: return buf + off, advance off. No free list, no search, no header.
//  reset: off = 0 -- every object allocated since the last reset is
//         reclaimed at once. That is the whole point, and the whole limit:
//         there is no way to free one object and keep the rest.
//  Alignment: Order needs 8-byte alignment and sizeof(Order) is a multiple
//  of 8, so the bumped pointer stays aligned. A type with stricter
//  alignment would need an align_up() step here.
// ---------------------------------------------------------------------------
class Arena {
public:
    explicit Arena(size_t capacity)
        : buf_(static_cast<char*>(::operator new(capacity))),
          capacity_(capacity) {}

    ~Arena() { ::operator delete(buf_); }

    void* alloc() {
        // Caller guarantees capacity: Part A/B size the arena exactly.
        // A production arena must grow or fail here, never overflow.
        void* p = buf_ + off_;
        off_ += sizeof(Order);
        return p;
    }

    void reset() { off_ = 0; }

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

private:
    char* buf_;
    size_t capacity_;
    size_t off_ = 0;
};

// ---------------------------------------------------------------------------
// Part A: allocate N objects, use them, free them all.
// Baseline: new/delete per object. Pool: alloc/dealloc per object.
// Arena: alloc per object, one reset() instead of N frees.
// ---------------------------------------------------------------------------
static double part_a(int kind, uint64_t expected) {
    const int kN = 500000;
    std::vector<Order*> v;
    v.reserve(kN);
    uint64_t sum = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (kind == 0) {
        for (int i = 0; i < kN; ++i) {
            Order* o = new Order();
            o->id = static_cast<uint64_t>(i);
            v.push_back(o);
        }
        for (Order* o : v) sum += o->id;
        for (Order* o : v) delete o;
    } else if (kind == 1) {
        Pool pool;
        for (int i = 0; i < kN; ++i) {
            Order* o = static_cast<Order*>(pool.alloc());
            o->id = static_cast<uint64_t>(i);
            v.push_back(o);
        }
        for (Order* o : v) sum += o->id;
        for (Order* o : v) pool.dealloc(o);
    } else {
        Arena arena(static_cast<size_t>(kN) * sizeof(Order));
        for (int i = 0; i < kN; ++i) {
            Order* o = static_cast<Order*>(arena.alloc());
            o->id = static_cast<uint64_t>(i);
            v.push_back(o);
        }
        for (Order* o : v) sum += o->id;
        arena.reset();  // one operation replaces N frees
    }
    auto t1 = std::chrono::steady_clock::now();
    if (sum != expected) {
        std::printf("  !! Part A checksum mismatch (kind %d): %llu vs %llu\n",
                    kind, (unsigned long long)sum,
                    (unsigned long long)expected);
    }
    do_not_optimize(sum);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------------------------------------------------------------------
// Part B: the lifecycle that actually matters in a matching engine.
// R rounds; each round allocates M orders, uses them, then releases all of
// them at once. The pool and the arena are created once and reused across
// rounds (steady state), exactly as a per-tick arena / long-lived pool
// would be. The pointer vector is also reused (clear, not re-reserved) so
// the timed cost is the Order allocation itself, not the vector's.
// ---------------------------------------------------------------------------
static double part_b(int kind, uint64_t expected_per_round) {
    const int kM = 100000;
    const int kRounds = 200;
    std::vector<Order*> v;
    v.reserve(kM);
    uint64_t sum = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (kind == 0) {
        for (int r = 0; r < kRounds; ++r) {
            v.clear();
            for (int i = 0; i < kM; ++i) {
                Order* o = new Order();
                o->id = static_cast<uint64_t>(i);
                v.push_back(o);
            }
            for (Order* o : v) sum += o->id;
            for (Order* o : v) delete o;
        }
    } else if (kind == 1) {
        Pool pool;
        for (int r = 0; r < kRounds; ++r) {
            v.clear();
            for (int i = 0; i < kM; ++i) {
                Order* o = static_cast<Order*>(pool.alloc());
                o->id = static_cast<uint64_t>(i);
                v.push_back(o);
            }
            for (Order* o : v) sum += o->id;
            for (Order* o : v) pool.dealloc(o);
        }
    } else {
        Arena arena(static_cast<size_t>(kM) * sizeof(Order));
        for (int r = 0; r < kRounds; ++r) {
            v.clear();
            for (int i = 0; i < kM; ++i) {
                Order* o = static_cast<Order*>(arena.alloc());
                o->id = static_cast<uint64_t>(i);
                v.push_back(o);
            }
            for (Order* o : v) sum += o->id;
            arena.reset();
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    uint64_t expected = expected_per_round * static_cast<uint64_t>(kRounds);
    if (sum != expected) {
        std::printf("  !! Part B checksum mismatch (kind %d): %llu vs %llu\n",
                    kind, (unsigned long long)sum,
                    (unsigned long long)expected);
    }
    do_not_optimize(sum);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------------------------------------------------------------------
// Part C: locality, isolated. Allocate N objects once (outside the timer),
// then time ONLY the traversal: 50 passes summing ids through the pointer
// array. Pool objects come from contiguous 512 KiB chunks; new objects
// come from wherever malloc put them. Any gap here is pure layout, not
// allocation speed, because allocation is not timed.
// ---------------------------------------------------------------------------
static double part_c(int kind) {
    const int kN = 500000;
    const int kPasses = 50;
    std::vector<Order*> v;
    v.reserve(kN);
    uint64_t sum = 0;
    double ms = 0;
    if (kind == 0) {
        for (int i = 0; i < kN; ++i) {
            Order* o = new Order();
            o->id = static_cast<uint64_t>(i);
            v.push_back(o);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int p = 0; p < kPasses; ++p)
            for (Order* o : v) sum += o->id;
        auto t1 = std::chrono::steady_clock::now();
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        for (Order* o : v) delete o;
    } else {
        Pool pool;
        for (int i = 0; i < kN; ++i) {
            Order* o = static_cast<Order*>(pool.alloc());
            o->id = static_cast<uint64_t>(i);
            v.push_back(o);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int p = 0; p < kPasses; ++p)
            for (Order* o : v) sum += o->id;
        auto t1 = std::chrono::steady_clock::now();
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    do_not_optimize(sum);
    return ms;
}

static void report(const char* label, const std::vector<double>& runs) {
    std::printf("  %-28s median %.1f ms  (runs:", label, median_ms(runs));
    for (double x : runs) std::printf(" %.1f", x);
    std::printf(")\n");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const uint64_t kSum500k = 500000ULL * 499999ULL / 2;  // 0+...+499999
    const uint64_t kSum100k = 100000ULL * 99999ULL / 2;   // 0+...+99999

    std::printf("== Part A: alloc all / use / free all, N = 500,000 (5 runs) ==\n");
    {
        std::vector<double> base, pool, arena;
        for (int r = 0; r < 5; ++r) base.push_back(part_a(0, kSum500k));
        for (int r = 0; r < 5; ++r) pool.push_back(part_a(1, kSum500k));
        for (int r = 0; r < 5; ++r) arena.push_back(part_a(2, kSum500k));
        report("new/delete", base);
        report("pool", pool);
        report("arena (reset, not N frees)", arena);
    }

    std::printf("\n== Part B: 200 rounds x 100,000 orders, release all each round (3 runs) ==\n");
    {
        std::vector<double> base, pool, arena;
        for (int r = 0; r < 3; ++r) base.push_back(part_b(0, kSum100k));
        for (int r = 0; r < 3; ++r) pool.push_back(part_b(1, kSum100k));
        for (int r = 0; r < 3; ++r) arena.push_back(part_b(2, kSum100k));
        report("new/delete", base);
        report("pool (reused)", pool);
        report("arena (reused, reset/round)", arena);
    }

    std::printf("\n== Part C: traversal only, 500,000 objects x 50 passes (5 runs) ==\n");
    {
        std::vector<double> base, pool;
        for (int r = 0; r < 5; ++r) base.push_back(part_c(0));
        for (int r = 0; r < 5; ++r) pool.push_back(part_c(1));
        report("new/delete objects", base);
        report("pool objects (contiguous chunks)", pool);
    }
    return 0;
}
