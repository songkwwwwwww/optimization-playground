// week17_cache_oblivious.cpp — W17: cache-oblivious layouts
//
//   Part A: matrix transpose 4096x4096 double — naive vs tiled(64) vs
//           recursive cache-oblivious (base 32)
//   Part B: binary search over 2^23-1 uint64 keys — sorted array vs
//           Eytzinger (BFS) layout vs van Emde Boas layout
//   Part C: matrix multiply 1024^3 double — naive ijk vs tiled(64) vs
//           recursive cache-oblivious (base 64)
//   Part D: 16x16 block sums over a 4096x4096 grid — row-major storage
//           + row-major block order vs row-major storage + Morton block
//           order vs Morton storage + Morton block order
//
// Build: g++ -O2 -march=native -std=c++17 -pthread week17_cache_oblivious.cpp -o week17_cache_oblivious
// Run:   ./week17_cache_oblivious
//
// Notes:
//  * "Cache-oblivious" = recursive divide-and-conquer that never asks how
//    big the cache is. The recursion creates subproblems of EVERY size, so
//    at every level of the memory hierarchy some subproblem fits. A tiled
//    (cache-aware) version needs the block size tuned to L1/L2/L3; the
//    recursive version is (up to constants) optimal for all of them at
//    once. This program measures whether that promise holds on this VM.
//  * THP is "always" here (W15), so all big buffers may collapse to 2 MiB
//    pages. That is the same for every variant, so comparisons are fair,
//    but absolute ns/step numbers include the THP effect.
//  * Memory: available RAM on this VM drifts (~700 MiB-1 GiB). Part B uses
//    2^23-1 keys (67 MiB per layout, 201 MiB peak) instead of 2^24 to stay
//    clear of the ceiling. Part A / Part D peak at 268 MiB each and free
//    their buffers before the next part starts.
//  * All kernels are noinline+noipa (W8 lesson: GCC cross-procedure
//    analysis folded whole benchmark loops into constants).
//  * Eytzinger build threads the array POSITION down the recursion
//    (children at 2i+1/2i+2); a sequential counter would silently build
//    pre-order layout and break the search. Part B self-tests this on a
//    small tree (h=10) before the big run.
//  * Block sums (Part D) use 4 accumulators: a single serial FP-add
//    chain would cap the loop at add latency and hide the layout effect.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <vector>

static void pin_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof set, &set) != 0)
        perror("pthread_setaffinity_np");
}

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double median3(double a, double b, double c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

// splitmix64, deterministic.
static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rng_next() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static volatile uint64_t sink_u64 = 0;
static volatile double sink_dbl = 0.0;

// ---------------------------------------------------------------------------
// Part A: transpose
// ---------------------------------------------------------------------------
static const int kTA = 4096;  // 4096x4096 double = 128 MiB per matrix

__attribute__((noinline, noipa))
static void transpose_naive(const double* in, double* out, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            out[(size_t)j * N + i] = in[(size_t)i * N + j];
}

__attribute__((noinline, noipa))
static void transpose_tiled(const double* in, double* out, int N, int B) {
    for (int bi = 0; bi < N; bi += B)
        for (int bj = 0; bj < N; bj += B)
            for (int i = bi; i < bi + B; ++i)
                for (int j = bj; j < bj + B; ++j)
                    out[(size_t)j * N + i] = in[(size_t)i * N + j];
}

// Recursive cache-oblivious transpose: split the square into 4 quadrants
// until it is small enough, then transpose directly. No block size is
// tuned to any cache: the recursion visits every block size on the way down.
__attribute__((noinline, noipa))
static void transpose_rec(const double* in, double* out, int N,
                          int r0, int c0, int size, int base) {
    if (size <= base) {
        for (int i = 0; i < size; ++i)
            for (int j = 0; j < size; ++j)
                out[(size_t)(c0 + j) * N + (r0 + i)] =
                    in[(size_t)(r0 + i) * N + (c0 + j)];
        return;
    }
    int h = size / 2;
    transpose_rec(in, out, N, r0, c0, h, base);
    transpose_rec(in, out, N, r0, c0 + h, h, base);
    transpose_rec(in, out, N, r0 + h, c0, h, base);
    transpose_rec(in, out, N, r0 + h, c0 + h, h, base);
}

static double checksum_dbl(const double* a, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += a[i];
    return s;
}

// ---------------------------------------------------------------------------
// Part B: search layouts
// ---------------------------------------------------------------------------
static const int kSearchH = 23;                 // tree height
static const uint64_t kSearchN = (1ULL << kSearchH) - 1;  // 8,388,607 keys
static const int kNQueries = 1000000;

__attribute__((noinline, noipa))
static int64_t sorted_search(const uint64_t* a, uint64_t n, uint64_t k) {
    uint64_t lo = 0, hi = n;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        if (a[mid] == k) return (int64_t)mid;
        if (k < a[mid]) hi = mid;
        else lo = mid + 1;
    }
    return -1;
}

// Eytzinger (BFS) layout: root first, then level by level. Children of
// node i are at 2i+1 and 2i+2. The top levels pack into a handful of
// cache lines, so they stay hot in L1/L2 across queries.
//
// NOTE: the build must place nodes by POSITION, not by a running
// counter. A counter produces pre-order (DFS) layout, which is NOT
// Eytzinger: the children of node i would no longer be at 2i+1/2i+2
// and the search would silently return -1 for most keys. (First draft
// of this program made exactly that mistake; the h=10 self-test in
// Part B caught it: bad=2026. Fixed by threading the position down
// the recursion.)
static void eytzinger_build_rec(const uint64_t* sorted, uint64_t* out,
                                uint64_t lo, uint64_t n, uint64_t pos) {
    if (n == 0) return;
    uint64_t mid = lo + n / 2;
    out[pos] = sorted[mid];
    eytzinger_build_rec(sorted, out, lo, mid - lo, 2 * pos + 1);
    eytzinger_build_rec(sorted, out, mid + 1, n - (mid - lo) - 1,
                        2 * pos + 2);
}

__attribute__((noinline, noipa))
static int64_t eytzinger_search(const uint64_t* a, uint64_t n, uint64_t k) {
    uint64_t i = 0;
    while (i < n) {
        if (a[i] == k) return (int64_t)i;
        i = (k < a[i]) ? (2 * i + 1) : (2 * i + 2);
    }
    return -1;
}

// van Emde Boas layout: recursive. A tree of height h is split into a top
// subtree of height ht = ceil(h/2) and 2^ht bottom subtrees of height
// hb = h - ht. The top subtree is laid out first, then the bottom
// subtrees in order, each recursively in vEB layout. No cache parameter
// anywhere: the layout is optimal for every cache size at once (Frigo et
// al., 1999).
//
// Build over a strided view of the sorted array: elements
// sorted[lo + i*stride], i in [0, count), count = 2^h - 1. The top
// subtree's nodes are the view indices i = (k+1)*2^hb - 1; bottom
// subtree j is the contiguous run i in [j*2^hb, (j+1)*2^hb - 2].
static void veb_build_rec(const uint64_t* sorted, uint64_t* out,
                          uint64_t lo, uint64_t stride, uint64_t count,
                          int h, uint64_t& pos) {
    if (count == 0) return;
    if (h == 1) {
        out[pos++] = sorted[lo];
        return;
    }
    int ht = (h + 1) / 2, hb = h - ht;
    uint64_t step = 1ULL << hb;             // 2^hb
    uint64_t top_count = (1ULL << ht) - 1;  // nodes in top subtree
    veb_build_rec(sorted, out, lo + (step - 1) * stride, stride * step,
                  top_count, ht, pos);
    for (uint64_t j = 0; j < (1ULL << ht); ++j)
        veb_build_rec(sorted, out, lo + j * step * stride, stride,
                      step - 1, hb, pos);
}

// vEB search, mirroring the layout recursion. Searching a subtree of
// height h: search its top subtree (ht levels); the path taken through
// the top subtree (ht bits) selects which bottom subtree to continue
// in; search that bottom subtree (hb levels). The returned "leaf" is
// the path bits (external-position index) when the key is absent:
// h == 1 base case returns 0 (go left) or 1 (go right); a parent
// combines leaf = top_leaf * 2^hb + bottom_leaf.
struct VebRes {
    bool found;
    uint64_t pos;   // valid if found
    uint64_t leaf;  // path bits, valid if !found
};

static VebRes veb_search_rec(const uint64_t* a, uint64_t base, int h,
                             uint64_t k) {
    if (h == 1) {
        if (a[base] == k) return {true, base, 0};
        return {false, 0, (k < a[base]) ? 0ULL : 1ULL};
    }
    int ht = (h + 1) / 2, hb = h - ht;
    VebRes r = veb_search_rec(a, base, ht, k);
    if (r.found) return r;
    uint64_t top_size = (1ULL << ht) - 1;
    uint64_t bot_size = (1ULL << hb) - 1;
    uint64_t bj = base + top_size + r.leaf * bot_size;
    VebRes r2 = veb_search_rec(a, bj, hb, k);
    if (r2.found) return r2;
    return {false, 0, r.leaf * (1ULL << hb) + r2.leaf};
}

__attribute__((noinline, noipa))
static int64_t veb_search(const uint64_t* a, int h, uint64_t k) {
    VebRes r = veb_search_rec(a, 0, h, k);
    return r.found ? (int64_t)r.pos : -1;
}

// ---------------------------------------------------------------------------
// Part C: matrix multiply
// ---------------------------------------------------------------------------
static const int kMC = 1024;  // 1024^3 double = 8 MiB per matrix

__attribute__((noinline, noipa))
static void matmul_naive(const double* A, const double* B, double* C,
                         int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < N; ++k)
                s += A[(size_t)i * N + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = s;
        }
}

__attribute__((noinline, noipa))
static void matmul_tiled(const double* A, const double* B, double* C,
                         int N, int T) {
    for (int bi = 0; bi < N; bi += T)
        for (int bk = 0; bk < N; bk += T)
            for (int bj = 0; bj < N; bj += T)
                for (int i = bi; i < bi + T; ++i)
                    for (int k = bk; k < bk + T; ++k) {
                        double a = A[(size_t)i * N + k];
                        for (int j = bj; j < bj + T; ++j)
                            C[(size_t)i * N + j] +=
                                a * B[(size_t)k * N + j];
                    }
}

// Recursive cache-oblivious matmul: C += A*B over the (i,j,k) cube,
// split into 8 sub-cubes until the base case. Base kernel is ikj order
// (contiguous inner loop over B's row).
__attribute__((noinline, noipa))
static void matmul_rec(const double* A, const double* B, double* C, int N,
                       int r0, int c0, int k0, int size, int base) {
    if (size <= base) {
        for (int i = 0; i < size; ++i)
            for (int k = 0; k < size; ++k) {
                double a = A[(size_t)(r0 + i) * N + (k0 + k)];
                for (int j = 0; j < size; ++j)
                    C[(size_t)(r0 + i) * N + (c0 + j)] +=
                        a * B[(size_t)(k0 + k) * N + (c0 + j)];
            }
        return;
    }
    int h = size / 2;
    matmul_rec(A, B, C, N, r0, c0, k0, h, base);
    matmul_rec(A, B, C, N, r0, c0, k0 + h, h, base);
    matmul_rec(A, B, C, N, r0, c0 + h, k0, h, base);
    matmul_rec(A, B, C, N, r0, c0 + h, k0 + h, h, base);
    matmul_rec(A, B, C, N, r0 + h, c0, k0, h, base);
    matmul_rec(A, B, C, N, r0 + h, c0, k0 + h, h, base);
    matmul_rec(A, B, C, N, r0 + h, c0 + h, k0, h, base);
    matmul_rec(A, B, C, N, r0 + h, c0 + h, k0 + h, h, base);
}

// ---------------------------------------------------------------------------
// Part D: Morton (Z-order) 2D layout
// ---------------------------------------------------------------------------
static const int kGD = 4096;  // 4096x4096 double = 128 MiB per copy
static const int kBlock = 16; // 16x16 blocks
static const int kBlocksPerSide = kGD / kBlock;  // 256
static const int kNBlocks = kBlocksPerSide * kBlocksPerSide;  // 65536

static uint32_t morton_tbl[256];
static void morton_init() {
    for (int i = 0; i < 256; ++i) {
        uint32_t v = 0;
        for (int b = 0; b < 8; ++b)
            if (i & (1 << b)) v |= 1u << (2 * b);
        morton_tbl[i] = v;
    }
}

// Interleave bits of x and y (x,y < 4096, 12 bits each) -> index < 2^24.
static inline uint32_t morton_encode(uint32_t x, uint32_t y) {
    return (morton_tbl[x & 0xff] | (morton_tbl[y & 0xff] << 1)) |
           (morton_tbl[(x >> 8) & 0xff] << 16) |
           (morton_tbl[(y >> 8) & 0xff] << 17);
}

// Sum one 16x16 block from a row-major grid. Four accumulators: a
// single `s += x` chain is a serial FP-add dependency (4-cycle latency
// per add), which would cap the loop at ~1 add / 4 cycles and hide the
// layout effect entirely behind latency. Four independent partial sums
// let the loads run at memory throughput instead.
__attribute__((noinline, noipa))
static double block_sum_rowmajor(const double* R, int N, int bx, int by) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int dy = 0; dy < kBlock; ++dy) {
        const double* row = R + (size_t)(by + dy) * N + bx;
        for (int dx = 0; dx < kBlock; dx += 4) {
            s0 += row[dx];
            s1 += row[dx + 1];
            s2 += row[dx + 2];
            s3 += row[dx + 3];
        }
    }
    return (s0 + s1) + (s2 + s3);
}

// Sum one 16x16 block from a Morton-ordered grid. An aligned 16x16 block
// occupies 256 CONSECUTIVE Morton indices starting at morton(bx, by),
// so this is a plain sequential read.
__attribute__((noinline, noipa))
static double block_sum_morton(const double* M, int bx, int by) {
    uint32_t base = morton_encode((uint32_t)bx, (uint32_t)by);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int i = 0; i < kBlock * kBlock; i += 4) {
        s0 += M[base + i];
        s1 += M[base + i + 1];
        s2 += M[base + i + 2];
        s3 += M[base + i + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    pin_cpu(0);
    morton_init();
    printf("week17 cache-oblivious layouts\n");
    printf("cpu: pinned to CPU 0, single-threaded\n");
    // THP state (W15: always on this VM).
    {
        FILE* f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
        char buf[128] = "?";
        if (f) {
            if (!fgets(buf, sizeof buf, f)) buf[0] = '?';
            fclose(f);
        }
        printf("THP: %s", buf);
    }
    printf("L1d 48 KiB/core, L2 1 MiB/core, L3 32 MiB (lscpu)\n\n");

    // ================= Part A: transpose =================
    {
        printf("=== Part A: transpose %dx%d double (%.0f MiB per matrix) ===\n",
               kTA, kTA, (double)kTA * kTA * 8 / (1 << 20));
        size_t n = (size_t)kTA * kTA;
        double* in = new double[n];
        double* out = new double[n];
        for (size_t i = 0; i < n; ++i) in[i] = (double)(i % 1000003) * 1e-6;
        double sum_in = checksum_dbl(in, n);

        double t_naive[3], t_tiled[3], t_tiled32[3], t_tiled16[3], t_rec[3], t_rec16[3];
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_s();
            transpose_naive(in, out, kTA);
            t_naive[rep] = now_s() - t0;
            t0 = now_s();
            transpose_tiled(in, out, kTA, 64);
            t_tiled[rep] = now_s() - t0;
            // Probes: a 64x64 double tile is 32 KiB per side, in+out =
            // 64 KiB > L1d 48 KiB, so 64 may be mis-tuned for L1.
            // 32x32 (8 KiB/side) and 16x16 (2 KiB/side) test that.
            t0 = now_s();
            transpose_tiled(in, out, kTA, 32);
            t_tiled32[rep] = now_s() - t0;
            t0 = now_s();
            transpose_tiled(in, out, kTA, 16);
            t_tiled16[rep] = now_s() - t0;
            t0 = now_s();
            transpose_rec(in, out, kTA, 0, 0, kTA, 32);
            t_rec[rep] = now_s() - t0;
            // Probe: recursive with base 16 — if the base case is where
            // the cache behaviour is decided, rec16 should match tiled16.
            t0 = now_s();
            transpose_rec(in, out, kTA, 0, 0, kTA, 16);
            t_rec16[rep] = now_s() - t0;
        }
        // Verify: spot-check + checksum (tolerance: fp sum order differs).
        int bad = 0;
        for (int q = 0; q < 1000; ++q) {
            int i = (int)(rng_next() % kTA), j = (int)(rng_next() % kTA);
            if (out[(size_t)j * kTA + i] != in[(size_t)i * kTA + j]) ++bad;
        }
        double sum_out = checksum_dbl(out, n);
        double traffic_gib = 2.0 * n * 8 / (1 << 30);
        printf("verify: spot-check bad=%d/1000, sum_in=%.6f sum_out=%.6f (rel diff %.2e)\n",
               bad, sum_in, sum_out,
               fabs(sum_in - sum_out) / fabs(sum_in));
        for (int rep = 0; rep < 3; ++rep)
            printf("rep%d: naive %.1f ms (%.2f GiB/s) | tiled64 %.1f ms (%.2f GiB/s) | tiled32 %.1f ms (%.2f GiB/s) | tiled16 %.1f ms (%.2f GiB/s) | recursive32 %.1f ms (%.2f GiB/s) | recursive16 %.1f ms (%.2f GiB/s)\n",
                   rep + 1, t_naive[rep] * 1e3, traffic_gib / t_naive[rep],
                   t_tiled[rep] * 1e3, traffic_gib / t_tiled[rep],
                   t_tiled32[rep] * 1e3, traffic_gib / t_tiled32[rep],
                   t_tiled16[rep] * 1e3, traffic_gib / t_tiled16[rep],
                   t_rec[rep] * 1e3, traffic_gib / t_rec[rep],
                   t_rec16[rep] * 1e3, traffic_gib / t_rec16[rep]);
        double m_naive = median3(t_naive[0], t_naive[1], t_naive[2]);
        double m_tiled = median3(t_tiled[0], t_tiled[1], t_tiled[2]);
        double m_tiled32 = median3(t_tiled32[0], t_tiled32[1], t_tiled32[2]);
        double m_tiled16 = median3(t_tiled16[0], t_tiled16[1], t_tiled16[2]);
        double m_rec = median3(t_rec[0], t_rec[1], t_rec[2]);
        double m_rec16 = median3(t_rec16[0], t_rec16[1], t_rec16[2]);
        printf("MEDIAN: naive %.1f ms | tiled64 %.1f ms (%.2fx) | tiled32 %.1f ms (%.2fx) | tiled16 %.1f ms (%.2fx) | recursive32 %.1f ms (%.2fx) | recursive16 %.1f ms (%.2fx, tiled16/rec16 %.2f)\n\n",
               m_naive * 1e3, m_tiled * 1e3, m_naive / m_tiled,
               m_tiled32 * 1e3, m_naive / m_tiled32,
               m_tiled16 * 1e3, m_naive / m_tiled16,
               m_rec * 1e3, m_naive / m_rec,
               m_rec16 * 1e3, m_naive / m_rec16, m_tiled16 / m_rec16);
        delete[] in;
        delete[] out;
    }

    // ================= Part B: search layouts =================
    {
        printf("=== Part B: binary search, %llu keys (%.0f MiB per layout), %d queries ===\n",
               (unsigned long long)kSearchN,
               (double)kSearchN * 8 / (1 << 20), kNQueries);
        // Correctness self-test on a small tree first (h=10, 1023 keys).
        {
            const int h = 10;
            const uint64_t n = (1ULL << h) - 1;
            std::vector<uint64_t> s(n), e(n), v(n);
            for (uint64_t i = 0; i < n; ++i) s[i] = 2 * i;  // even keys
            uint64_t pos = 0;
            eytzinger_build_rec(s.data(), e.data(), 0, n, 0);
            pos = 0;
            veb_build_rec(s.data(), v.data(), 0, 1, n, h, pos);
            int bad = 0;
            for (uint64_t i = 0; i < n; ++i) {
                uint64_t k = s[i];
                if (eytzinger_search(e.data(), n, k) < 0 ||
                    veb_search(v.data(), h, k) < 0)
                    ++bad;
                // absent key (odd) must miss everywhere
                if (eytzinger_search(e.data(), n, k + 1) >= 0 ||
                    veb_search(v.data(), h, k + 1) >= 0 ||
                    sorted_search(s.data(), n, k + 1) >= 0)
                    ++bad;
                // found position must hold the key
                int64_t p = veb_search(v.data(), h, k);
                if (p < 0 || v[p] != k) ++bad;
                p = eytzinger_search(e.data(), n, k);
                if (p < 0 || e[p] != k) ++bad;
            }
            printf("self-test h=10: bad=%d (0 expected)\n", bad);
        }

        uint64_t* sorted = new uint64_t[kSearchN];
        uint64_t* eyt = new uint64_t[kSearchN];
        uint64_t* veb = new uint64_t[kSearchN];
        for (uint64_t i = 0; i < kSearchN; ++i) sorted[i] = rng_next();
        double t0 = now_s();
        std::sort(sorted, sorted + kSearchN);
        printf("sort %.2f s\n", now_s() - t0);

        t0 = now_s();
        eytzinger_build_rec(sorted, eyt, 0, kSearchN, 0);
        printf("eytzinger build %.2f s\n", now_s() - t0);
        t0 = now_s();
        uint64_t pos = 0;
        veb_build_rec(sorted, veb, 0, 1, kSearchN, kSearchH, pos);
        printf("veb build %.2f s (pos=%llu)\n", now_s() - t0,
               (unsigned long long)pos);

        // Queries: 1M keys sampled uniformly from the array (all present).
        std::vector<uint64_t> queries(kNQueries);
        for (int i = 0; i < kNQueries; ++i)
            queries[i] = sorted[rng_next() % kSearchN];

        double t_sorted[3], t_eyt[3], t_veb[3];
        uint64_t chk_sorted = 0, chk_eyt = 0, chk_veb = 0;
        for (int rep = 0; rep < 3; ++rep) {
            uint64_t c = 0;
            t0 = now_s();
            for (int i = 0; i < kNQueries; ++i)
                c += (uint64_t)sorted_search(sorted, kSearchN, queries[i]);
            t_sorted[rep] = now_s() - t0;
            chk_sorted += c;
            c = 0;
            t0 = now_s();
            for (int i = 0; i < kNQueries; ++i)
                c += (uint64_t)eytzinger_search(eyt, kSearchN, queries[i]);
            t_eyt[rep] = now_s() - t0;
            chk_eyt += c;
            c = 0;
            t0 = now_s();
            for (int i = 0; i < kNQueries; ++i)
                c += (uint64_t)veb_search(veb, kSearchH, queries[i]);
            t_veb[rep] = now_s() - t0;
            chk_veb += c;
        }
        sink_u64 = chk_sorted + chk_eyt + chk_veb;
        for (int rep = 0; rep < 3; ++rep)
            printf("rep%d: sorted %.1f ns/q | eytzinger %.1f ns/q | veb %.1f ns/q\n",
                   rep + 1, t_sorted[rep] * 1e9 / kNQueries,
                   t_eyt[rep] * 1e9 / kNQueries,
                   t_veb[rep] * 1e9 / kNQueries);
        double m_s = median3(t_sorted[0], t_sorted[1], t_sorted[2]);
        double m_e = median3(t_eyt[0], t_eyt[1], t_eyt[2]);
        double m_v = median3(t_veb[0], t_veb[1], t_veb[2]);
        printf("MEDIAN ns/query: sorted %.1f | eytzinger %.1f (%.2fx) | veb %.1f (%.2fx, eyt/veb %.2f)\n",
               m_s * 1e9 / kNQueries, m_e * 1e9 / kNQueries, m_s / m_e,
               m_v * 1e9 / kNQueries, m_s / m_v, m_e / m_v);
        printf("checksums: sorted %llu eyt %llu veb %llu (must differ: positions differ by layout)\n\n",
               (unsigned long long)chk_sorted, (unsigned long long)chk_eyt,
               (unsigned long long)chk_veb);
        delete[] sorted;
        delete[] eyt;
        delete[] veb;
    }

    // ================= Part C: matmul =================
    {
        printf("=== Part C: matmul %d^3 double (%.0f MiB per matrix) ===\n",
               kMC, (double)kMC * kMC * 8 / (1 << 20));
        size_t n = (size_t)kMC * kMC;
        double* A = new double[n];
        double* B = new double[n];
        double* C = new double[n];
        for (size_t i = 0; i < n; ++i) {
            A[i] = (double)(rng_next() % 1000) * 0.001;
            B[i] = (double)(rng_next() % 1000) * 0.001;
        }
        double t_naive[3], t_tiled[3], t_rec[3];
        double sum_naive = 0, sum_tiled = 0, sum_rec = 0;
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_s();
            matmul_naive(A, B, C, kMC);
            t_naive[rep] = now_s() - t0;
            sum_naive = checksum_dbl(C, n);
            memset(C, 0, n * sizeof(double));
            t0 = now_s();
            matmul_tiled(A, B, C, kMC, 64);
            t_tiled[rep] = now_s() - t0;
            sum_tiled = checksum_dbl(C, n);
            memset(C, 0, n * sizeof(double));
            t0 = now_s();
            matmul_rec(A, B, C, kMC, 0, 0, 0, kMC, 64);
            t_rec[rep] = now_s() - t0;
            sum_rec = checksum_dbl(C, n);
            memset(C, 0, n * sizeof(double));
            printf("rep%d: naive %.2f s | tiled64 %.2f s | recursive64 %.2f s\n",
                   rep + 1, t_naive[rep], t_tiled[rep], t_rec[rep]);
        }
        double gflops = 2.0 * (double)kMC * kMC * kMC / 1e9;
        double m_naive = median3(t_naive[0], t_naive[1], t_naive[2]);
        double m_tiled = median3(t_tiled[0], t_tiled[1], t_tiled[2]);
        double m_rec = median3(t_rec[0], t_rec[1], t_rec[2]);
        printf("verify: sum naive=%.6f tiled=%.6f rec=%.6f (rel diff tiled %.2e, rec %.2e)\n",
               sum_naive, sum_tiled, sum_rec,
               fabs(sum_naive - sum_tiled) / fabs(sum_naive),
               fabs(sum_naive - sum_rec) / fabs(sum_naive));
        printf("MEDIAN: naive %.2f s (%.2f GFLOP/s) | tiled64 %.2f s (%.2f GFLOP/s, %.2fx) | recursive64 %.2f s (%.2f GFLOP/s, %.2fx, tiled/rec %.2f)\n\n",
               m_naive, gflops / m_naive, m_tiled, gflops / m_tiled,
               m_naive / m_tiled, m_rec, gflops / m_rec, m_naive / m_rec,
               m_tiled / m_rec);
        delete[] A;
        delete[] B;
        delete[] C;
    }

    // ================= Part D: Morton block sums =================
    {
        printf("=== Part D: 16x16 block sums, %dx%d grid (%.0f MiB per copy), %d blocks ===\n",
               kGD, kGD, (double)kGD * kGD * 8 / (1 << 20), kNBlocks);
        size_t n = (size_t)kGD * kGD;
        double* R = new double[n];
        double* M = new double[n];
        for (size_t i = 0; i < n; ++i) R[i] = (double)(i % 1000) * 0.001;
        double t0 = now_s();
        for (int y = 0; y < kGD; ++y)
            for (int x = 0; x < kGD; ++x)
                M[morton_encode((uint32_t)x, (uint32_t)y)] = R[(size_t)y * kGD + x];
        printf("morton build %.2f s\n", now_s() - t0);
        double sum_R = checksum_dbl(R, n);
        double sum_M = checksum_dbl(M, n);
        printf("verify: sum row-major=%.6f morton=%.6f (rel diff %.2e)\n",
               sum_R, sum_M, fabs(sum_R - sum_M) / fabs(sum_R));

        // Block order in Morton order: order[idx] = (bx, by).
        std::vector<int> obx(kNBlocks), oby(kNBlocks);
        for (int by = 0; by < kGD; by += kBlock)
            for (int bx = 0; bx < kGD; bx += kBlock) {
                uint32_t idx = morton_encode((uint32_t)(bx / kBlock),
                                             (uint32_t)(by / kBlock));
                obx[idx] = bx;
                oby[idx] = by;
            }

        // Each rep = 3 full sweeps over all 65,536 blocks.
        const int kSweeps = 3;
        double t_a[3], t_b[3], t_c[3];
        double tot_a = 0, tot_b = 0, tot_c = 0;
        for (int rep = 0; rep < 3; ++rep) {
            double s = 0;
            t0 = now_s();
            for (int sw = 0; sw < kSweeps; ++sw)
                for (int by = 0; by < kGD; by += kBlock)
                    for (int bx = 0; bx < kGD; bx += kBlock)
                        s += block_sum_rowmajor(R, kGD, bx, by);
            t_a[rep] = now_s() - t0;
            tot_a = s;
            s = 0;
            t0 = now_s();
            for (int sw = 0; sw < kSweeps; ++sw)
                for (int idx = 0; idx < kNBlocks; ++idx)
                    s += block_sum_rowmajor(R, kGD, obx[idx], oby[idx]);
            t_b[rep] = now_s() - t0;
            tot_b = s;
            s = 0;
            t0 = now_s();
            for (int sw = 0; sw < kSweeps; ++sw)
                for (int idx = 0; idx < kNBlocks; ++idx)
                    s += block_sum_morton(M, obx[idx], oby[idx]);
            t_c[rep] = now_s() - t0;
            tot_c = s;
        }
        sink_dbl = tot_a + tot_b + tot_c;
        double sweep_gib = (double)n * 8 * kSweeps / (1 << 30);
        for (int rep = 0; rep < 3; ++rep)
            printf("rep%d: (a) row-major %.1f ms/sweep (%.2f GiB/s) | (b) morton-order %.1f ms/sweep (%.2f GiB/s) | (c) morton-store %.1f ms/sweep (%.2f GiB/s)\n",
                   rep + 1, t_a[rep] * 1e3 / kSweeps, sweep_gib / t_a[rep] * kSweeps / kSweeps,
                   t_b[rep] * 1e3 / kSweeps, sweep_gib / t_b[rep] * kSweeps / kSweeps,
                   t_c[rep] * 1e3 / kSweeps, sweep_gib / t_c[rep] * kSweeps / kSweeps);
        double m_a = median3(t_a[0], t_a[1], t_a[2]) / kSweeps;
        double m_b = median3(t_b[0], t_b[1], t_b[2]) / kSweeps;
        double m_c = median3(t_c[0], t_c[1], t_c[2]) / kSweeps;
        printf("verify: totals a=%.6f b=%.6f c=%.6f (rel diff b %.2e, c %.2e)\n",
               tot_a, tot_b, tot_c,
               fabs(tot_a - tot_b) / fabs(tot_a),
               fabs(tot_a - tot_c) / fabs(tot_a));
        printf("MEDIAN ms/sweep: (a) %.1f | (b) %.1f (a/b %.2f) | (c) %.1f (a/c %.2f, b/c %.2f)\n\n",
               m_a * 1e3, m_b * 1e3, m_a / m_b, m_c * 1e3, m_a / m_c,
               m_b / m_c);
        delete[] R;
        delete[] M;
    }

    printf("done.\n");
    return 0;
}
