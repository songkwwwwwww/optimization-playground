// week16_numa.cpp — W16: NUMA (Non-Uniform Memory Access)
//
//   Part A: environment probe — nodes, distance, balancing, policy syscalls
//   Part B: first-touch placement — which CPU touches first, where do pages land?
//           (verified with /proc/self/numa_maps)
//   Part C: pointer-chase latency — same-core vs cross-core first-touch
//   Part D: memory-bandwidth scaling — 1 / 2 / 4 threads, shared buffer
//   Part E: memory-policy comparison — default vs MPOL_BIND vs MPOL_INTERLEAVE
//
// Build: g++ -O2 -march=native -std=c++17 -pthread week16_numa.cpp -o week16_numa
// Run:   ./week16_numa
//
// Notes:
//  * This VM has ONE NUMA node (node0, CPUs 0-3, distance 10 to itself).
//    There is no remote node, so local-vs-remote latency CANNOT be measured
//    here. Parts B/C/E are therefore controls: they run the exact apparatus
//    that would show a remote penalty on multi-node hardware, and the honest
//    result on this VM is "no difference". The model for what remote costs
//    on real 2-socket hardware is in the .md (labelled MODEL, not measured).
//  * libnuma headers (numa.h / numaif.h) are NOT installed, but
//    libnuma.so.1 exists. All NUMA policy calls go through raw syscalls
//    (SYS_mbind / SYS_set_mempolicy / SYS_get_mempolicy / SYS_move_pages).
//  * Buffers use MADV_NOHUGEPAGE: this VM runs THP in "always" mode (W15),
//    and a silently-collapsed 2 MiB page would change first-touch timing
//    6x and pollute the comparison. 128 MiB is used (not 256) because this
//    VM currently has ~500 MiB free.

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

static const size_t kBufMiB = 128;
static const size_t kBufSize = kBufMiB << 20;
static const size_t kPage4K = 4096;
static const size_t kCacheLine = 64;

// Volatile sink for the warmup sweep (prevents elision).
static volatile uint64_t warmup_sink = 0;

// MPOL modes (from <linux/mempolicy.h>, no libnuma headers installed).
#define MPOL_DEFAULT 0
#define MPOL_BIND 2
#define MPOL_INTERLEAVE 3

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
static uint64_t rnd64() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Extracts one line (by key prefix, key includes the colon) from a
// /proc-style file; returns "<unreadable>" or "<not found>" on failure.
static std::string read_file_line(const char* path, const char* key) {
    FILE* f = fopen(path, "r");
    if (!f) return std::string("<unreadable: ") + strerror(errno) + ">";
    char line[256];
    std::string out = "<not found>";
    size_t klen = strlen(key);
    while (fgets(line, sizeof line, f))
        if (strncmp(line, key, klen) == 0) {
            size_t n = strlen(line);
            while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == ' '))
                line[--n] = '\0';
            out = line;
            break;
        }
    fclose(f);
    return out;
}

static std::string read_file_str(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return std::string("<unreadable: ") + strerror(errno) + ">";
    char buf[1024];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == ' '))
        buf[--n] = '\0';
    return std::string(buf);
}

static long meminfo_value(const char* key) {
    // key must include the trailing colon, e.g. "MemTotal:".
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

// ---- NUMA syscalls (no libnuma headers) ----------------------------------

static int sys_get_mempolicy(int* mode, unsigned long* nodemask,
                             unsigned long maxnode, void* addr,
                             unsigned long flags) {
    return (int)syscall(SYS_get_mempolicy, mode, nodemask, maxnode, addr,
                        flags);
}

static int sys_set_mempolicy(int mode, const unsigned long* nodemask,
                             unsigned long maxnode) {
    return (int)syscall(SYS_set_mempolicy, mode, nodemask, maxnode);
}

static int sys_mbind(void* addr, unsigned long len, int mode,
                     const unsigned long* nodemask, unsigned long maxnode,
                     unsigned flags) {
    return (int)syscall(SYS_mbind, addr, len, mode, nodemask, maxnode, flags);
}

static int sys_move_pages(pid_t pid, unsigned long nr_pages, void** pages,
                          const int* nodes, int* status, int flags) {
    return (int)syscall(SYS_move_pages, pid, nr_pages, pages, nodes, status,
                        flags);
}

// ---- /proc/self/numa_maps --------------------------------------------------
// Sums "N0=" fields: how many pages of this process sit on node 0.
static long numa_maps_node0_pages() {
    FILE* f = fopen("/proc/self/numa_maps", "r");
    if (!f) return -1;
    char line[1024];
    long total = 0;
    while (fgets(line, sizeof line, f)) {
        char* p = strstr(line, "N0=");
        if (p) total += strtol(p + 3, nullptr, 10);
    }
    fclose(f);
    return total;
}

// ---- buffer helpers -------------------------------------------------------

static void* alloc_4k(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }
    // THP "always" would silently collapse this into 2 MiB pages (W15);
    // first-touch timing must count 4 KiB faults, so forbid it.
    if (madvise(p, bytes, MADV_NOHUGEPAGE) != 0) perror("madvise NOHUGEPAGE");
    return p;
}

// First-touch: write one byte per 4 KiB page, then read it back and sum
// (the read-back + printed sink stop the compiler eliding the stores).
static double first_touch(char* buf, size_t bytes, long* sink_out) {
    const size_t npages = bytes / kPage4K;
    double t0 = now_s();
    for (size_t i = 0; i < npages; ++i) buf[i * kPage4K] = 1;
    long sink = 0;
    for (size_t i = 0; i < npages; ++i) sink += buf[i * kPage4K];
    double t1 = now_s();
    if (sink_out) *sink_out = sink;
    return t1 - t0;
}

// ---- pointer chase (single-cycle random permutation, W15 method) -----------

struct ChaseArray {
    uint32_t* next = nullptr;
    size_t nlines = 0;  // number of 64 B lines
};

static ChaseArray build_chase(size_t bytes) {
    ChaseArray ca;
    ca.nlines = bytes / kCacheLine;
    ca.next = (uint32_t*)alloc_4k(bytes);
    // Fill: line i holds the index of the next line (only first 4 bytes used).
    std::vector<uint32_t> perm(ca.nlines);
    for (size_t i = 0; i < ca.nlines; ++i) perm[i] = (uint32_t)i;
    for (size_t i = ca.nlines - 1; i > 0; --i) {
        size_t j = rnd64() % (i + 1);
        std::swap(perm[i], perm[j]);
    }
    // Stitch cycles into one single cycle: walk the permutation, and when a
    // cycle closes before covering all lines, splice in an unvisited line.
    std::vector<char> seen(ca.nlines, 0);
    std::vector<uint32_t> order;
    order.reserve(ca.nlines);
    size_t start = 0;
    while (order.size() < ca.nlines) {
        size_t cur = start;
        while (!seen[cur]) {
            seen[cur] = 1;
            order.push_back((uint32_t)cur);
            cur = perm[cur];
        }
        if (order.size() < ca.nlines) {
            for (size_t i = 0; i < ca.nlines; ++i)
                if (!seen[i]) {
                    start = i;
                    break;
                }
        }
    }
    for (size_t i = 0; i < ca.nlines; ++i)
        ca.next[order[i] * (kCacheLine / sizeof(uint32_t))] =
            order[(i + 1) % ca.nlines];
    return ca;
}

// Chase nlines steps starting at line 0; returns ns/step. Verifies the walk
// returns to line 0 after exactly nlines steps (single cycle check).
static double chase_ns_per_step(const ChaseArray& ca, bool* ok_out) {
    const uint32_t* next = ca.next;
    const size_t n = ca.nlines;
    uint32_t idx = 0;
    double t0 = now_s();
    for (size_t i = 0; i < n; ++i)
        idx = next[idx * (kCacheLine / sizeof(uint32_t))];
    double t1 = now_s();
    if (ok_out) *ok_out = (idx == 0);
    return (t1 - t0) * 1e9 / (double)n;
}

// ---- sequential scan -------------------------------------------------------

static double scan_gib_per_s(const uint64_t* buf, size_t nwords, int passes,
                             uint64_t* sum_out) {
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    double t0 = now_s();
    for (int p = 0; p < passes; ++p)
        for (size_t i = 0; i < nwords; i += 4) {
            s0 += buf[i];
            s1 += buf[i + 1];
            s2 += buf[i + 2];
            s3 += buf[i + 3];
        }
    double t1 = now_s();
    if (sum_out) *sum_out = s0 + s1 + s2 + s3;
    double gib = (double)nwords * sizeof(uint64_t) * passes / (1 << 30);
    return gib / (t1 - t0);
}

// ============================================================================

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);  // unbuffered stdout (W13 lesson)
    pin_cpu(0);
    printf("week16_numa: 4 vCPU, AMD EPYC 9D25, g++ 13.3, "
           "-O2 -march=native -pthread, buffer %zu MiB\n",
           kBufMiB);

    // ---- Part A: environment probe ----------------------------------------
    printf("\n== Part A: environment probe ==\n");
    printf("nodes online : %s\n",
           read_file_str("/sys/devices/system/node/online").c_str());
    printf("node0 cpus   : %s\n",
           read_file_str("/sys/devices/system/node/node0/cpulist").c_str());
    printf("node0 distance: %s\n",
           read_file_str("/sys/devices/system/node/node0/distance").c_str());
    printf("node0 MemTotal: %s\n",
           read_file_line("/sys/devices/system/node/node0/meminfo",
                          "Node 0 MemTotal:").c_str());
    printf("numa_balancing: %s\n",
           read_file_str("/proc/sys/kernel/numa_balancing").c_str());
    printf("MemTotal     : %ld KiB, MemFree: %ld KiB\n",
           meminfo_value("MemTotal:"), meminfo_value("MemFree:"));
    printf("node1 exists : %s\n",
           access("/sys/devices/system/node/node1", F_OK) == 0 ? "YES"
                                                               : "NO");

    int mode = -1;
    int rc = sys_get_mempolicy(&mode, nullptr, 0, nullptr, 0);
    printf("get_mempolicy default: rc=%d mode=%d (0=MPOL_DEFAULT)\n", rc,
           mode);

    // mbind to a node that does not exist must fail.
    {
        void* p = alloc_4k(kPage4K);
        unsigned long mask = 1UL << 1;  // node 1
        errno = 0;
        rc = sys_mbind(p, kPage4K, MPOL_BIND, &mask, 64, 0);
        printf("mbind(node1): rc=%d errno=%d (%s)\n", rc, errno,
               strerror(errno));
        munmap(p, kPage4K);
    }
    // move_pages probe: move 1 own page to node 0 (must work) and to
    // node 1 (must fail).
    {
        void* p = alloc_4k(kPage4K);
        ((char*)p)[0] = 1;
        void* pages[1] = {p};
        int nodes[1] = {0};
        int status[1] = {-99};
        errno = 0;
        rc = sys_move_pages(0, 1, pages, nodes, status, 0);
        printf("move_pages -> node0: rc=%d errno=%d (%s) status=%d\n", rc,
               errno, strerror(errno), status[0]);
        nodes[0] = 1;
        status[0] = -99;
        errno = 0;
        rc = sys_move_pages(0, 1, pages, nodes, status, 0);
        printf("move_pages -> node1: rc=%d errno=%d (%s) status=%d\n", rc,
               errno, strerror(errno), status[0]);
        munmap(p, kPage4K);
    }

    // ---- Part B: first-touch placement ------------------------------------
    printf("\n== Part B: first-touch placement (128 MiB, 4 KiB pages) ==\n");
    printf("touching thread pinned to CPU0 vs CPU3; pages counted via "
           "/proc/self/numa_maps (N0=)\n");
    for (int cpu : {0, 3}) {
        double reps[3];
        long sink = 0;
        for (int r = 0; r < 3; ++r) {
            // Baseline N0 pages BEFORE the mapping: numa_maps counts the
            // whole process, so the buffer's pages are the delta.
            long n0_before = numa_maps_node0_pages();
            char* buf = (char*)alloc_4k(kBufSize);
            double t = 0;
            std::thread th([&] {
                pin_cpu(cpu);
                t = first_touch(buf, kBufSize, &sink);
            });
            th.join();
            reps[r] = t * 1e3;  // ms
            long n0_after = numa_maps_node0_pages();
            printf("  cpu%d rep%d: %.1f ms (sink=%ld, N0 delta=%ld of %zu)\n",
                   cpu, r + 1, reps[r], sink, n0_after - n0_before,
                   kBufSize / kPage4K);
            munmap(buf, kBufSize);
        }
        printf("  cpu%d first-touch median: %.1f ms (%.0f ns/page)\n", cpu,
               median3(reps[0], reps[1], reps[2]),
               median3(reps[0], reps[1], reps[2]) * 1e6 /
                   (kBufSize / kPage4K));
    }

    // ---- Part C: pointer chase, same-core vs cross-core first-touch -------
    printf("\n== Part C: pointer chase 128 MiB, first-touched by CPU0 ==\n");
    {
        ChaseArray ca = build_chase(kBufSize);
        // First-touch the whole array from CPU0 (writes already happened in
        // build_chase on the main thread, pinned to CPU0).
        // ABA: cpu0 -> cpu3 -> cpu0 again. If the second cpu0 run returns
        // to ~177 ns, the gap is per-CPU; if it stays ~197 ns, it is drift.
        for (int chase_cpu : {0, 3, 0}) {
            double reps[3];
            bool ok = false;
            for (int r = 0; r < 3; ++r) {
                double ns = 0;
                std::thread th([&] {
                    pin_cpu(chase_cpu);
                    ns = chase_ns_per_step(ca, &ok);
                });
                th.join();
                reps[r] = ns;
            }
            printf("  chase on cpu%d: %.1f / %.1f / %.1f ns/step, median "
                   "%.1f, cycle-ok=%d\n",
                   chase_cpu, reps[0], reps[1], reps[2],
                   median3(reps[0], reps[1], reps[2]), (int)ok);
        }
        munmap(ca.next, kBufSize);
    }

    // ---- Part D: bandwidth scaling ----------------------------------------
    printf("\n== Part D: sequential-scan bandwidth scaling (shared 128 MiB) "
           "==\n");
    {
        uint64_t* buf = (uint64_t*)alloc_4k(kBufSize);
        const size_t nwords = kBufSize / sizeof(uint64_t);
        for (size_t i = 0; i < nwords; ++i) buf[i] = 1;  // expected sum known
        const int passes = 30;  // ~80 ms per rep at ~50 GiB/s; 10 was noisy
        const uint64_t expected =
            (uint64_t)nwords * (uint64_t)passes;  // per full-buffer scan
        for (int nthreads : {1, 2, 4}) {
            double reps[3];
            uint64_t sum = 0;
            // One untimed warmup sweep so rep1 is not a cold outlier.
            // Sums go to a volatile sink so the compiler cannot elide it.
            {
                const size_t chunk = nwords / nthreads;
                std::vector<std::thread> ths;
                for (int t = 0; t < nthreads; ++t)
                    ths.emplace_back([&, t] {
                        pin_cpu(t);
                        uint64_t s = 0;
                        const uint64_t* p = buf + t * chunk;
                        for (size_t i = 0; i < chunk; ++i) s += p[i];
                        warmup_sink += s;
                    });
                for (auto& th : ths) th.join();
            }
            for (int r = 0; r < 3; ++r) {
                const size_t chunk = nwords / nthreads;
                double t0 = now_s();
                std::vector<std::thread> ths;
                std::vector<uint64_t> sums(nthreads, 0);
                for (int t = 0; t < nthreads; ++t) {
                    ths.emplace_back([&, t] {
                        pin_cpu(t);  // CPUs 0..3, all on node0
                        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        const uint64_t* p = buf + t * chunk;
                        for (int pass = 0; pass < passes; ++pass)
                            for (size_t i = 0; i < chunk; i += 4) {
                                s0 += p[i];
                                s1 += p[i + 1];
                                s2 += p[i + 2];
                                s3 += p[i + 3];
                            }
                        sums[t] = s0 + s1 + s2 + s3;
                    });
                }
                for (auto& th : ths) th.join();
                double t1 = now_s();
                sum = 0;
                for (auto s : sums) sum += s;
                double gib = (double)kBufSize * passes / (1 << 30);
                reps[r] = gib / (t1 - t0);
            }
            printf("  %d thread(s): %.1f / %.1f / %.1f GiB/s, median %.1f "
                   "(checksum %s: %llu vs %llu)\n",
                   nthreads, reps[0], reps[1], reps[2],
                   median3(reps[0], reps[1], reps[2]),
                   sum == expected ? "OK" : "MISMATCH",
                   (unsigned long long)sum, (unsigned long long)expected);
        }
        (void)scan_gib_per_s;  // helper kept for reuse; unused here
        munmap(buf, kBufSize);
    }

    // ---- Part E: memory-policy comparison ---------------------------------
    printf("\n== Part E: memory policy — default vs BIND(node0) vs "
           "INTERLEAVE(node0) ==\n");
    printf("single node: all three policies collapse to node0; this is a "
           "control\n");
    struct Policy {
        const char* name;
        int mode;
    };
    const Policy policies[] = {{"default", MPOL_DEFAULT},
                               {"BIND node0", MPOL_BIND},
                               {"INTERLEAVE node0", MPOL_INTERLEAVE}};
    for (const auto& pol : policies) {
        // Apply policy to the calling thread, then allocate + first-touch.
        unsigned long mask = 1UL << 0;
        if (pol.mode != MPOL_DEFAULT) {
            rc = sys_set_mempolicy(pol.mode, &mask, 64);
            if (rc != 0)
                printf("  %s: set_mempolicy failed errno=%d (%s)\n", pol.name,
                       errno, strerror(errno));
        }
        int cur = -1;
        sys_get_mempolicy(&cur, nullptr, 0, nullptr, 0);
        double reps[3];
        long sink = 0;
        for (int r = 0; r < 3; ++r) {
            char* buf = (char*)alloc_4k(kBufSize);
            reps[r] = first_touch(buf, kBufSize, &sink) * 1e3;
            munmap(buf, kBufSize);
        }
        printf("  %-16s get_mempolicy mode=%d, first-touch median %.1f ms "
               "(sink=%ld)\n",
               pol.name, cur, median3(reps[0], reps[1], reps[2]), sink);
        // Restore default policy before the next case.
        sys_set_mempolicy(MPOL_DEFAULT, nullptr, 0);
    }
    int cur = -1;
    sys_get_mempolicy(&cur, nullptr, 0, nullptr, 0);
    printf("policy restored to default (mode=%d)\n", cur);

    printf("\ndone.\n");
    return 0;
}
