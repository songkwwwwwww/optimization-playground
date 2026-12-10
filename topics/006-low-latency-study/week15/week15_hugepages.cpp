// week15_hugepages.cpp — W15: huge page / TLB
//
//   Part A: pointer-chase latency vs working set (forced 4 KiB pages)
//   Part B: 256 MiB chase, 4 KiB vs THP (2 MiB huge pages)
//   Part C: sequential scan bandwidth, 256 MiB, 4 KiB vs THP
//   Part D: first-touch (page fault) cost, 256 MiB, 4 KiB vs THP
//   Part E: environment probe (hugetlb pool, 1 GiB pages, THP counters)
//
// Build: g++ -O2 -march=native -std=c++17 -pthread week15_hugepages.cpp -o week15_hugepages
// Run:   ./week15_hugepages
//
// Notes:
//  * Pointer chase uses a random single-cycle permutation, so the walk
//    visits every cache line exactly once per cycle (no stride regularity
//    for the hardware prefetcher to exploit, no cycle collapse).
//  * The 4 KiB control uses MADV_NOHUGEPAGE because this VM runs THP in
//    "always" mode; without it the "4 KiB" case would silently collapse.
//  * THP coverage is verified through /proc/self/smaps_rollup
//    (AnonHugePages) and printed next to every THP result.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << 26)
#endif

static const size_t kPage4K = 4096;
static const size_t kHuge2M = 2UL << 20;
static const size_t kCacheLine = 64;

static void pin_cpu0() {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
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
static uint64_t rnd64() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// ---- environment helpers -------------------------------------------------

static long anon_huge_kb() {
    FILE* f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "AnonHugePages: %ld kB", &v) == 1) break;
    fclose(f);
    return v;
}

static long vmstat_counter(const char* key) {
    FILE* f = fopen("/proc/vmstat", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    size_t klen = strlen(key);
    while (fgets(line, sizeof line, f))
        if (strncmp(line, key, klen) == 0 && sscanf(line + klen, "%ld", &v) == 1)
            break;
    fclose(f);
    return v;
}

static long meminfo_value(const char* key) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    size_t klen = strlen(key);
    while (fgets(line, sizeof line, f))
        if (strncmp(line, key, klen) == 0 && sscanf(line + klen, "%ld", &v) == 1)
            break;
    fclose(f);
    return v;
}

static long read_long_file(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    long v = -1;
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

// mmap a 2 MiB-aligned region of `size` bytes (size must be a multiple of
// 2 MiB). Returns the aligned base; the slop before/after is unmapped.
static void* alloc_aligned_2m(size_t size) {
    void* raw = mmap(nullptr, size + kHuge2M, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return MAP_FAILED;
    uintptr_t base = (uintptr_t)raw;
    uintptr_t aligned = (base + kHuge2M - 1) & ~(kHuge2M - 1);
    if (aligned != base) munmap(raw, aligned - base);
    uintptr_t end = aligned + size;
    uintptr_t raw_end = base + size + kHuge2M;
    if (raw_end > end) munmap((void*)end, raw_end - end);
    return (void*)aligned;
}

// Touch one byte per 4 KiB page (forces faults, writes value 1 at each
// page start so a later full scan has a known checksum = #pages).
static void touch_all_pages(char* p, size_t size) {
    volatile char* c = (volatile char*)p;
    for (size_t o = 0; o < size; o += kPage4K) c[o] = 1;
}

// ---- single-cycle random permutation chase -------------------------------
//
// Array holds one uint64 "next line index" at the start of every 64-byte
// line. Build a random permutation, then stitch its cycles into one cycle
// so the chase visits every line exactly once per lap.
struct ChaseArray {
    char* base = nullptr;   // size bytes, one uint64 next-index per 64 B line
    size_t size = 0;
    size_t lines = 0;
};

static bool build_chase(ChaseArray& a) {
    const size_t n = a.lines;
    uint32_t* perm = (uint32_t*)malloc(n * sizeof(uint32_t));
    uint8_t* seen = (uint8_t*)calloc(n, 1);
    if (!perm || !seen) { free(perm); free(seen); return false; }
    for (size_t i = 0; i < n; ++i) perm[i] = (uint32_t)i;
    for (size_t i = n - 1; i >= 1; --i) {
        size_t j = (size_t)(rnd64() % (i + 1));
        std::swap(perm[i], perm[j]);
    }
    // perm[i] = next index after i. Stitch cycles: collect one representative
    // per cycle (first unvisited node of each cycle), then swap successors.
    uint32_t* reps = (uint32_t*)malloc(n * sizeof(uint32_t));
    size_t nreps = 0;
    for (size_t i = 0; i < n; ++i) {
        if (seen[i]) continue;
        size_t cur = i;
        do { seen[cur] = 1; cur = perm[cur]; } while (cur != i);
        reps[nreps++] = (uint32_t)i;
    }
    for (size_t k = 1; k < nreps; ++k)
        std::swap(perm[reps[0]], perm[reps[k]]);
    free(reps);
    free(seen);
    uint64_t* lines = (uint64_t*)a.base;
    for (size_t i = 0; i < n; ++i) lines[i * (kCacheLine / 8)] = perm[i];
    free(perm);
    // Verify: walk n steps from 0, must return to 0 exactly at step n.
    size_t p = 0;
    for (size_t i = 0; i < n; ++i) p = lines[p * (kCacheLine / 8)];
    if (p != 0) return false;
    return true;
}

// Dependent pointer chase. Returns final index (checksum) and ns/step.
static double chase_ns_per_step(const ChaseArray& a, uint64_t steps,
                                uint64_t* out_final) {
    const uint64_t* lines = (const uint64_t*)a.base;
    uint64_t p = 0;
    double t0 = now_s();
    for (uint64_t i = 0; i < steps; ++i) p = lines[p * (kCacheLine / 8)];
    double t1 = now_s();
    if (out_final) *out_final = p;
    return (t1 - t0) * 1e9 / (double)steps;
}

static double chase_median(const ChaseArray& a, uint64_t steps) {
    uint64_t f0, f1, f2;
    double r0 = chase_ns_per_step(a, steps, &f0);
    double r1 = chase_ns_per_step(a, steps, &f1);
    double r2 = chase_ns_per_step(a, steps, &f2);
    // The three runs start from the same node 0 but walk different numbers
    // of laps; final indices differ, which is expected. Print one checksum.
    printf("    (final idx %llu/%llu/%llu)", (unsigned long long)f0,
           (unsigned long long)f1, (unsigned long long)f2);
    return median3(r0, r1, r2);
}

// ---- sequential scan ------------------------------------------------------

static double scan_gib_per_s(const char* p, size_t size, uint64_t* out_sum) {
    const uint64_t* u = (const uint64_t*)p;
    size_t n = size / 8;
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    double t0 = now_s();
    for (size_t i = 0; i < n; i += 4) {
        s0 += u[i];
        s1 += u[i + 1];
        s2 += u[i + 2];
        s3 += u[i + 3];
    }
    double t1 = now_s();
    *out_sum = s0 + s1 + s2 + s3;
    return (double)size / (t1 - t0) / (1UL << 30);
}

// ---- main -----------------------------------------------------------------

int main() {
    pin_cpu0();
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("== W15 huge page / TLB ==\n");
    printf("pagesize=%ld  hugepagesize=%ld kB  nr_hugepages=%ld\n",
           sysconf(_SC_PAGESIZE), meminfo_value("Hugepagesize:"),
           read_long_file("/proc/sys/vm/nr_hugepages"));
    printf("thp_fault_alloc(start)=%ld thp_fault_fallback(start)=%ld\n",
           vmstat_counter("thp_fault_alloc"), vmstat_counter("thp_fault_fallback"));

    // ---------------- Part A: chase latency vs working set (4 KiB pages) --
    printf("\n-- Part A: pointer-chase latency vs working set (4 KiB pages) --\n");
    printf("size      ns/step (median of 3)\n");
    static const size_t kSizes[] = {64UL << 10, 256UL << 10, 1UL << 20,
                                    4UL << 20, 8UL << 20, 16UL << 20,
                                    32UL << 20, 64UL << 20, 128UL << 20,
                                    256UL << 20};
    for (size_t sz : kSizes) {
        ChaseArray a;
        a.size = sz;
        a.lines = sz / kCacheLine;
        a.base = (char*)alloc_aligned_2m(sz);
        if (a.base == MAP_FAILED) { printf("%8zu MiB: mmap failed\n", sz >> 20); continue; }
        if (madvise(a.base, sz, MADV_NOHUGEPAGE)) perror("madvise NOHUGEPAGE");
        touch_all_pages(a.base, sz);
        if (!build_chase(a)) { printf("%8zu MiB: chase build FAILED\n", sz >> 20); munmap(a.base, sz); continue; }
        uint64_t steps = sz <= (4UL << 20) ? 20000000ULL : sz <= (32UL << 20) ? 10000000ULL : 5000000ULL;
        double ns = chase_median(a, steps);
        printf("%8zu %s: %7.1f ns/step\n", sz >= (1UL << 20) ? sz >> 20 : sz >> 10,
               sz >= (1UL << 20) ? "MiB" : "KiB", ns);
        munmap(a.base, sz);
    }

    // ---------------- Part B: 256 MiB chase, 4 KiB vs THP ------------------
    const size_t kBig = 256UL << 20;
    printf("\n-- Part B: 256 MiB pointer chase, 4 KiB vs THP --\n");
    for (int mode = 0; mode < 2; ++mode) {
        const bool thp = mode == 1;
        ChaseArray a;
        a.size = kBig;
        a.lines = kBig / kCacheLine;
        a.base = (char*)alloc_aligned_2m(kBig);
        if (a.base == MAP_FAILED) { printf("THP/4K: mmap failed\n"); continue; }
        long before = anon_huge_kb();
        if (madvise(a.base, kBig, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE))
            perror("madvise");
        touch_all_pages(a.base, kBig);
        long after = anon_huge_kb();
        if (!build_chase(a)) { printf("%s: chase build FAILED\n", thp ? "THP" : "4K"); munmap(a.base, kBig); continue; }
        double ns = chase_median(a, 5000000ULL);
        printf("%s: %7.1f ns/step   AnonHugePages %ld -> %ld kB (%.0f%% of 256 MiB)\n",
               thp ? "THP " : "4K  ", ns, before, after,
               100.0 * (after - before) / (double)(kBig >> 10));
        munmap(a.base, kBig);
    }

    // ---------------- Part C: sequential scan, 256 MiB ----------------------
    printf("\n-- Part C: sequential scan bandwidth, 256 MiB (steady state) --\n");
    for (int mode = 0; mode < 2; ++mode) {
        const bool thp = mode == 1;
        char* p = (char*)alloc_aligned_2m(kBig);
        if (p == MAP_FAILED) { printf("scan: mmap failed\n"); continue; }
        if (madvise(p, kBig, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE))
            perror("madvise");
        touch_all_pages(p, kBig);  // also warms the array; expected sum = #pages
        uint64_t s;
        double g0 = scan_gib_per_s(p, kBig, &s);
        double g1 = scan_gib_per_s(p, kBig, &s);
        double g2 = scan_gib_per_s(p, kBig, &s);
        printf("%s: %.1f / %.1f / %.1f GiB/s (median %.1f)  checksum=%llu (expect %llu)\n",
               thp ? "THP " : "4K  ", g0, g1, g2, median3(g0, g1, g2),
               (unsigned long long)s, (unsigned long long)(kBig / kPage4K));
        munmap(p, kBig);
    }

    // ---------------- Part D: first-touch (page fault) cost -----------------
    printf("\n-- Part D: first-touch cost, fresh 256 MiB mapping --\n");
    for (int mode = 0; mode < 2; ++mode) {
        const bool thp = mode == 1;
        double t[3];
        long huge_after = -1;
        for (int r = 0; r < 3; ++r) {
            char* p = (char*)alloc_aligned_2m(kBig);
            if (p == MAP_FAILED) { printf("fault: mmap failed\n"); t[r] = -1; continue; }
            if (madvise(p, kBig, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE))
                perror("madvise");
            double t0 = now_s();
            touch_all_pages(p, kBig);
            t[r] = (now_s() - t0) * 1e3;  // ms
            if (r == 2) huge_after = anon_huge_kb();
            munmap(p, kBig);
        }
        printf("%s: %.1f / %.1f / %.1f ms (median %.1f ms, %.0f ns/page)",
               thp ? "THP " : "4K  ", t[0], t[1], t[2], median3(t[0], t[1], t[2]),
               median3(t[0], t[1], t[2]) * 1e6 / (double)(kBig / kPage4K));
        if (thp) printf("  AnonHugePages after last rep: %ld kB (%.0f%%)",
                        huge_after, 100.0 * huge_after / (double)(kBig >> 10));
        printf("\n");
    }

    // ---------------- Part E: environment probe -----------------------------
    printf("\n-- Part E: environment probe --\n");
    printf("nr_hugepages=%ld (pool; /proc/sys is read-only here)\n",
           read_long_file("/proc/sys/vm/nr_hugepages"));
    void* h = mmap(nullptr, kHuge2M, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    printf("MAP_HUGETLB 2 MiB: %s (errno=%d %s)\n",
           h == MAP_FAILED ? "FAILED" : "OK", errno, strerror(errno));
    if (h != MAP_FAILED) munmap(h, kHuge2M);
    void* g = mmap(nullptr, 1UL << 30, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
    printf("MAP_HUGETLB 1 GiB: %s (errno=%d %s)\n",
           g == MAP_FAILED ? "FAILED" : "OK", errno, strerror(errno));
    if (g != MAP_FAILED) munmap(g, 1UL << 30);
    printf("thp_fault_alloc(end)=%ld thp_fault_fallback(end)=%ld "
           "thp_collapse_alloc(end)=%ld\n",
           vmstat_counter("thp_fault_alloc"), vmstat_counter("thp_fault_fallback"),
           vmstat_counter("thp_collapse_alloc"));
    printf("== done ==\n");
    return 0;
}
