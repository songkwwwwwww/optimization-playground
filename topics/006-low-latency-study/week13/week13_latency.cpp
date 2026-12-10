// week13_latency.cpp — W13 지연 측정 심화: RDTSC, 히스토그램, 테일 레이턴시
//
// 측정 도구 자체가 주제다. 평균만 보면 안 보이는 것:
//  - 클럭을 읽는 비용 (RDTSC vs clock_gettime)
//  - 분포의 꼬리 (p50은 멀쩡한데 p99.9이 터지는 경우)
//  - 협조적 누락 (coordinated omission): 측정이 늦은 요청을 빼먹는 함정
//  - RDTSC의 함정 (직렬화 없음, 주파수, 코어 간 동기)
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week13_latency.cpp -o week13_latency
// 실행: ./week13_latency   (약 10초)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>
#include <immintrin.h>

static double g_ghz = 1.5; // TSC tick 수 / ns (calibrate_ghz에서 실측으로 교정)

static inline uint64_t rdtsc_raw() { return __rdtsc(); }
// 측정 시작: lfence로 이전 명령을 끝내고 TSC를 읽는다.
static inline uint64_t tsc_start() { _mm_lfence(); return __rdtsc(); }
// 측정 종료: rdtscp는 이전 명령이 끝날 때까지 기다렸다가 TSC를 읽는다.
static inline uint64_t tsc_end() {
    uint32_t aux;
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}
static inline double ticks_to_ns(uint64_t ticks) {
    return static_cast<double>(ticks) / g_ghz;
}

// ---- 유틸 ----
static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

struct Stats {
    double mean, p50, p90, p99, p999, p9999, maxv, minv;
};
static Stats percentiles(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) {
        size_t i = static_cast<size_t>(q * (v.size() - 1));
        return v[i];
    };
    double sum = 0;
    for (double x : v) sum += x;
    Stats s;
    s.mean = sum / v.size();
    s.minv = v.front();
    s.p50 = at(0.50);
    s.p90 = at(0.90);
    s.p99 = at(0.99);
    s.p999 = at(0.999);
    s.p9999 = at(0.9999);
    s.maxv = v.back();
    return s;
}
static void print_stats(const char* name, const Stats& s) {
    printf("  %-28s mean %9.1f  min %9.1f  p50 %9.1f  p90 %9.1f  p99 %9.1f  "
           "p99.9 %9.1f  p99.99 %9.1f  max %9.1f ns\n",
           name, s.mean, s.minv, s.p50, s.p90, s.p99, s.p999, s.p9999, s.maxv);
}

// ---- Part A: TSC 주파수 교정 ----
static double calibrate_ghz() {
    double reps[3];
    for (int r = 0; r < 3; r++) {
        auto w0 = std::chrono::steady_clock::now();
        uint64_t c0 = rdtsc_raw();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        uint64_t c1 = rdtsc_raw();
        auto w1 = std::chrono::steady_clock::now();
        double wall_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(w1 - w0).count();
        reps[r] = (c1 - c0) / wall_ns; // tick / ns = GHz
    }
    std::sort(reps, reps + 3);
    return reps[1];
}

// ---- Part A: 클럭 읽기 비용 ----
// 빈 루프 비용을 빼서 클럭 1회 읽기 순수 비용을 잰다.
static double clock_cost_rdtsc(int iters) {
    uint64_t sink = 0;
    uint64_t s = tsc_start();
    for (int i = 0; i < iters; i++) sink ^= rdtsc_raw();
    uint64_t e = tsc_end();
    asm volatile("" : "+r"(sink) : : "memory"); // escape
    return ticks_to_ns(e - s) / iters;
}
static double clock_cost_rdtscp(int iters) {
    uint64_t sink = 0;
    uint32_t aux;
    uint64_t s = tsc_start();
    for (int i = 0; i < iters; i++) sink ^= __rdtscp(&aux);
    uint64_t e = tsc_end();
    asm volatile("" : "+r"(sink) : : "memory");
    return ticks_to_ns(e - s) / iters;
}
static double clock_cost_serialized_pair(int iters) {
    uint64_t sink = 0;
    uint64_t s = tsc_start();
    for (int i = 0; i < iters; i++) {
        uint64_t a = tsc_start();
        uint64_t b = tsc_end();
        sink ^= (b - a);
    }
    uint64_t e = tsc_end();
    asm volatile("" : "+r"(sink) : : "memory");
    return ticks_to_ns(e - s) / iters;
}
static double clock_cost_gettime(int iters, clockid_t clk) {
    struct timespec ts;
    uint64_t sink = 0;
    uint64_t s = tsc_start();
    for (int i = 0; i < iters; i++) {
        clock_gettime(clk, &ts);
        sink ^= static_cast<uint64_t>(ts.tv_nsec);
    }
    uint64_t e = tsc_end();
    asm volatile("" : "+r"(sink) : : "memory");
    return ticks_to_ns(e - s) / iters;
}
static double clock_cost_chrono(int iters) {
    uint64_t sink = 0;
    uint64_t s = tsc_start();
    for (int i = 0; i < iters; i++) {
        auto t = std::chrono::steady_clock::now();
        sink ^= static_cast<uint64_t>(t.time_since_epoch().count());
    }
    uint64_t e = tsc_end();
    asm volatile("" : "+r"(sink) : : "memory");
    return ticks_to_ns(e - s) / iters;
}
static double empty_loop_cost(int iters) {
    uint64_t sink = 0;
    uint64_t s = tsc_start();
    for (int i = 0; i < iters; i++) sink ^= static_cast<uint64_t>(i);
    uint64_t e = tsc_end();
    asm volatile("" : "+r"(sink) : : "memory");
    return ticks_to_ns(e - s) / iters;
}

// ---- Part B: 포인터 체이싱 지연 분포 ----
// 128MiB 배열을 무작위 순열로 체이싱하면 거의 매 단계 DRAM 미스가 난다.
static std::vector<uint32_t> build_chase_array(size_t n) {
    std::vector<uint32_t> idx(n);
    for (size_t i = 0; i < n; i++) idx[i] = static_cast<uint32_t>(i);
    uint64_t rng = 0x123456789abcdefULL;
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = splitmix64(rng) % (i + 1);
        std::swap(idx[i], idx[j]);
    }
    return idx;
}

static void chase_histogram(const std::vector<uint32_t>& idx, int steps,
                            std::vector<double>& out, bool cold_touch,
                            uint8_t* cold, size_t cold_pages) {
    const volatile uint32_t* p = idx.data();
    uint32_t cur = 0;
    uint64_t cold_sum = 0;
    size_t page = 0;
    out.clear();
    out.reserve(steps);
    for (int i = 0; i < steps; i++) {
        uint64_t s = tsc_start();
        cur = p[cur]; // 의존 체인: 다음 주소가 이 로드에 달려 있다
        if (cold_touch && (i & 1023) == 0 && page < cold_pages) {
            cold[page * 4096] = 1; // 아직 안 건드린 페이지: minor fault + 제로화
            cold_sum += cold[page * 4096];
            page++;
        }
        uint64_t e = tsc_end();
        out.push_back(ticks_to_ns(e - s));
    }
    asm volatile("" : "+r"(cur), "+r"(cold_sum) : : "memory");
    printf("  (체크섬 cur=%u cold_sum=%llu)\n", cur,
           (unsigned long long)cold_sum);
}

static void print_histogram(const std::vector<double>& v) {
    // 고정 구간 히스토그램 (ns)
    static const double edges[] = {25, 50, 100, 200, 500, 1000, 10000, 100000};
    size_t buckets[10] = {};
    for (double x : v) {
        size_t b = 0;
        while (b < 8 && x >= edges[b]) b++;
        buckets[b]++;
    }
    const char* labels[9] = {"<25ns", "25-50", "50-100", "100-200", "200-500",
                             "500-1us", "1-10us", "10-100us", ">=100us"};
    printf("  히스토그램 (총 %zu개):\n", v.size());
    for (int b = 0; b < 9; b++) {
        printf("    %-8s %6zu  %5.2f%%  ", labels[b], buckets[b],
               100.0 * buckets[b] / v.size());
        int bar = static_cast<int>(50.0 * buckets[b] / v.size());
        for (int k = 0; k < bar; k++) putchar('#');
        putchar('\n');
    }
}

// ---- Part C: 협조적 누락 (coordinated omission) ----
// 요청이 10us 간격으로 도착하는 서버를 흉내 낸다. 처리 시간은 보통 2us,
// 1000번째마다 500us짜리 멈춤이 낀다. 두 가지 지연을 잰다:
//  (a) 서비스 시간만: 핸들러가 시작한 뒤 끝날 때까지
//  (b) 도착~완료: 요청이 도착한 시각부터 끝날 때까지 (대기열 포함)
static void spin_until(uint64_t target) {
    while (rdtsc_raw() < target) _mm_pause();
}
static void coordinated_omission() {
    const int N = 100000;
    const double period_ns = 10000.0; // 10us 간격
    const uint64_t period_ticks = static_cast<uint64_t>(period_ns * g_ghz);
    const uint64_t svc_ticks = static_cast<uint64_t>(2000.0 * g_ghz);   // 2us
    const uint64_t stall_ticks = static_cast<uint64_t>(500000.0 * g_ghz); // 500us
    std::vector<double> svc, e2e;
    svc.reserve(N);
    e2e.reserve(N);
    uint64_t next_arrival = tsc_start() + static_cast<uint64_t>(1000.0 * g_ghz);
    for (int i = 0; i < N; i++) {
        // 도착 시각까지 유휴 대기 (실제 서버의 idle 상태)
        spin_until(next_arrival);
        uint64_t begin = rdtsc_raw();
        spin_until(begin + ((i % 1000 == 999) ? stall_ticks : svc_ticks));
        uint64_t end = rdtsc_raw();
        svc.push_back(ticks_to_ns(end - begin));
        e2e.push_back(ticks_to_ns(end - next_arrival));
        next_arrival += period_ticks;
    }
    print_stats("서비스 시간만 (a)", percentiles(svc));
    print_stats("도착~완료 (b)", percentiles(e2e));
    // 멈춤 뒤에 몇 개의 요청이 밀렸는지
    int queued = 0;
    for (double x : e2e)
        if (x > 20000.0) queued++;
    printf("  도착~완료 20us 초과 요청: %d개 / %d개 (%.2f%%)\n", queued, N,
           100.0 * queued / N);
}

// ---- Part D1: 직렬화 없는 rdtsc의 거짓말 ----
// 같은 DRAM 미스 로드를 (a) 생 rdtsc, (b) 직렬화 rdtsc로 잰다.
static void rdtsc_pitfall(const std::vector<uint32_t>& idx, int steps) {
    const volatile uint32_t* p = idx.data();
    uint32_t cur = 0;
    std::vector<double> raw, ser;
    raw.reserve(steps);
    ser.reserve(steps);
    for (int i = 0; i < steps; i++) {
        uint64_t s = __rdtsc();
        cur = p[cur];
        uint64_t e = __rdtsc();
        raw.push_back(ticks_to_ns(e - s));
    }
    for (int i = 0; i < steps; i++) {
        uint64_t s = tsc_start();
        cur = p[cur];
        uint64_t e = tsc_end();
        ser.push_back(ticks_to_ns(e - s));
    }
    print_stats("(a) 생 rdtsc (fence 없음)", percentiles(raw));
    print_stats("(b) 직렬화 rdtsc", percentiles(ser));
    int zero = 0;
    for (double x : raw)
        if (x < 1.0) zero++;
    printf("  (a)에서 1ns 미만으로 측정된 경우: %d개 / %d개\n", zero, steps);
    asm volatile("" : "+r"(cur) : : "memory");
}

// ---- Part D2: 코어 간 TSC 어긋남 상한 ----
static void cross_core_skew() {
    printf("  두 스레드를 CPU 0 / CPU 1에 고정하고 동시에 TSC를 읽는다\n");
    printf("  (깨어나는 시차까지 포함된 상한값이다):\n");
    for (int rep = 0; rep < 5; rep++) {
        std::atomic<int> go{0};
        uint64_t t[2] = {0, 0};
        auto worker = [&](int cpu, int slot) {
            pin_to_cpu(cpu);
            while (go.load(std::memory_order_acquire) == 0) _mm_pause();
            uint32_t aux; t[slot] = __rdtscp(&aux);
        };
        std::thread th0(worker, 0, 0);
        std::thread th1(worker, 1, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        go.store(1, std::memory_order_release);
        th0.join();
        th1.join();
        int64_t d = static_cast<int64_t>(t[1]) - static_cast<int64_t>(t[0]);
        printf("    rep %d: CPU1 - CPU0 = %+lld tick = %+.1f ns\n", rep,
               (long long)d, ticks_to_ns(d < 0 ? -d : d) * (d < 0 ? -1 : 1));
    }
}

// ---- Part D3: invariant TSC — 유휴 vs 바쁨 상태에서 TSC 속도 ----
static double ghz_during(bool busy, int ms) {
    uint64_t c0 = rdtsc_raw();
    auto w0 = std::chrono::steady_clock::now();
    if (busy) {
        uint64_t target = c0 + static_cast<uint64_t>(ms * 1e6 * g_ghz);
        volatile uint64_t sink = 0;
        while (rdtsc_raw() < target) sink += 1;
        (void)sink;
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
    uint64_t c1 = rdtsc_raw();
    auto w1 = std::chrono::steady_clock::now();
    double wall_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(w1 - w0).count();
    return (c1 - c0) / wall_ns;
}

int main() {
    pin_to_cpu(0);
    printf("== W13 지연 측정 심화: RDTSC, 히스토그램, 테일 레이턴시 ==\n");
    printf("  CPU: ");
    fflush(stdout);
    system("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2");
    printf("  flags constant_tsc/nonstop_tsc/rdtscp: ");
    fflush(stdout);
    system("grep -m1 flags /proc/cpuinfo | tr ' ' '\\n' | grep -E "
           "'^(constant_tsc|nonstop_tsc|rdtscp)$' | tr '\\n' ' '; echo");

    printf("\n[Part A] TSC 주파수 교정 + 클럭 읽기 비용\n");
    g_ghz = calibrate_ghz();
    printf("  TSC 주파수: %.4f GHz (200ms 수면 3회 중앙값)\n", g_ghz);
    const int ITERS = 1000000;
    double empty = empty_loop_cost(ITERS);
    printf("  빈 루프 1회: %.2f ns\n", empty);
    double cost[6];
    const char* names[6] = {"rdtsc (생)", "rdtscp", "직렬화 쌍 (start+end)",
                            "clock_gettime(MONOTONIC)",
                            "clock_gettime(MONOTONIC_RAW)",
                            "steady_clock::now()"};
    double reps[3];
    auto med3 = [&](double (*f)(int)) {
        for (int r = 0; r < 3; r++) reps[r] = f(ITERS);
        std::sort(reps, reps + 3);
        return reps[1];
    };
    cost[0] = med3(clock_cost_rdtsc);
    cost[1] = med3(clock_cost_rdtscp);
    cost[2] = med3(clock_cost_serialized_pair);
    cost[3] = med3([](int n) { return clock_cost_gettime(n, CLOCK_MONOTONIC); });
    cost[4] = med3([](int n) { return clock_cost_gettime(n, CLOCK_MONOTONIC_RAW); });
    cost[5] = med3(clock_cost_chrono);
    for (int i = 0; i < 6; i++)
        printf("  %-32s %7.2f ns/회  (빈 루프 제외 약 %.2f ns)\n", names[i],
               cost[i], cost[i] - empty);

    printf("\n[Part B] 포인터 체이싱 지연 분포 (128MiB 무작위 순열, 20만 단계)\n");
    auto idx = build_chase_array(32u << 20); // 32M entry = 128MiB
    std::vector<double> lat;
    printf("  B1: 순수 체이싱\n");
    chase_histogram(idx, 200000, lat, false, nullptr, 0);
    print_stats("B1 체이싱 1단계", percentiles(lat));
    print_histogram(lat);

    printf("  B2: 1024단계마다 새 페이지 1장 건드리기 (minor fault 주입)\n");
    size_t cold_pages = 512;
    uint8_t* cold = static_cast<uint8_t*>(mmap(
        nullptr, cold_pages * 4096, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (cold == MAP_FAILED) {
        perror("mmap cold");
        return 1;
    }
    chase_histogram(idx, 200000, lat, true, cold, cold_pages);
    print_stats("B2 체이싱+주기적 cold page", percentiles(lat));
    print_histogram(lat);
    munmap(cold, cold_pages * 4096);

    printf("\n[Part C] 협조적 누락: 10us 간격 도착, 1000번째마다 500us 멈춤\n");
    coordinated_omission();

    printf("\n[Part D1] 직렬화 없는 rdtsc의 거짓말 (같은 DRAM 미스 로드)\n");
    rdtsc_pitfall(idx, 100000);

    printf("\n[Part D2] 코어 간 TSC 어긋남\n");
    cross_core_skew();

    printf("\n[Part D3] invariant TSC: 유휴(sleep) vs 바쁨(spin) 상태의 TSC 속도\n");
    for (int r = 0; r < 2; r++) {
        double idle = ghz_during(false, 300);
        double busy = ghz_during(true, 300);
        printf("  rep %d: sleep 중 %.4f GHz / spin 중 %.4f GHz (차이 %.2f%%)\n",
               r, idle, busy, 100.0 * (busy - idle) / idle);
    }

    printf("\n완료.\n");
    return 0;
}
