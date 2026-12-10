// week01_cache_locality.cpp
//
// Week 1. 캐시 지역성(Cache Locality)
//   - Part 1: False Sharing — 패딩 없는 공유 카운터 vs 캐시 라인 패딩
//   - Part 2: AoS vs SoA — 데이터 지역성에 따른 순회 성능
//
// 컴파일: g++ -O2 -march=native -std=c++17 week01_cache_locality.cpp -o week01 -pthread
// 실행:   ./week01
//         (가능하면 taskset -c 0-1 ./week01 처럼 코어를 고정하고 실행)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace util {

// 벤치마크 대상 연산이 컴파일러에 의해 통째로 제거되는 것을 방지
template <typename T>
inline void do_not_optimize(T& value) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+m"(value));
#else
    volatile T sink = value;
    (void)sink;
#endif
}

inline double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// warm-up 1회 + 측정 runs회, 중앙값 반환
template <typename F>
double median_ms(F&& f, int runs = 5) {
    std::vector<double> ts;
    ts.reserve(static_cast<std::size_t>(runs));
    f();  // warm-up: 캐시/분기예측/주파수 안정화
    for (int i = 0; i < runs; ++i) {
        double t0 = now_ms();
        f();
        ts.push_back(now_ms() - t0);
    }
    std::size_t mid = ts.size() / 2;
    std::nth_element(ts.begin(), ts.begin() + static_cast<long>(mid), ts.end());
    return ts[mid];
}

}  // namespace util

namespace part1 {

constexpr int kThreads = 4;
constexpr long kIters = 10'000'000L;

// (A) 최적화 전: 4개의 atomic 카운터가 32바이트 안에 옹기종기 → 캐시 라인 1개 공유
struct Unpadded {
    std::atomic<long> c[kThreads];
};

// (B) 최적화 후: 스레드마다 64바이트 전용 캐시 라인
struct Padded {
    alignas(64) std::atomic<long> c;
};

template <typename Get>
long run(Get get) {
    std::vector<std::thread> ths;
    ths.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        ths.emplace_back([&, t] {
            std::atomic<long>& my = get(t);
            for (long i = 0; i < kIters; ++i)
                my.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : ths) th.join();
    long sum = 0;
    for (int t = 0; t < kThreads; ++t) sum += get(t).load(std::memory_order_relaxed);
    return sum;
}

void demo() {
    static_assert(std::atomic<long>::is_always_lock_free, "atomic<long> must be lock-free");
    static_assert(sizeof(Unpadded) == 32, "4 x 8B = 32B, fits in one cache line");
    static_assert(sizeof(Padded) == 64, "one counter per cache line");

    std::cout << "=== Part 1. False Sharing ===\n";
    std::cout << "스레드 " << kThreads << "개, 스레드당 " << kIters << "회 fetch_add\n";

    Unpadded u{};
    Padded p[kThreads]{};

    long s1 = 0, s2 = 0;
    double t_unpadded =
        util::median_ms([&] { s1 = run([&](int t) -> std::atomic<long>& { return u.c[t]; }); }, 3);
    double t_padded =
        util::median_ms([&] { s2 = run([&](int t) -> std::atomic<long>& { return p[t].c; }); }, 3);

    util::do_not_optimize(s1);
    util::do_not_optimize(s2);
    const long expected = 4L * kThreads * kIters;  // warm-up 1회 + 측정 3회
    std::cout << "[최적화 전] 패딩 없음   : " << t_unpadded << " ms"
              << " (합계 " << s1 << (s1 == expected ? ", OK" : ", MISMATCH!") << ")\n";
    std::cout << "[최적화 후] 캐시라인 패딩: " << t_padded << " ms"
              << " (합계 " << s2 << (s2 == expected ? ", OK" : ", MISMATCH!") << ")\n";
    std::cout << "-> " << t_unpadded / t_padded << "배 빠름\n\n";
}

}  // namespace part1

namespace part2 {

constexpr std::size_t kN = 2'000'000;

// (A) 최적화 전: Array of Structs. 64바이트짜리 구조체 안에 hot/cold 필드가 섞여 있음
struct ParticleAoS {
    double x, y, z;     // 위치 (이번 연산에선 안 씀: cold)
    double vx, vy, vz;  // 속도 (hot)
    double mass;        // (hot)
    std::int64_t id;    // (cold)
};
static_assert(sizeof(ParticleAoS) == 64, "AoS 원소 64B = 캐시 라인 1개");

// (B) 최적화 후: Struct of Arrays. hot 필드끼리 연속 배치
struct ParticleSoA {
    std::vector<double> vx, vy, vz, mass;  // hot만 별도 배열
    std::vector<double> x, y, z;           // cold
    std::vector<std::int64_t> id;          // cold
    explicit ParticleSoA(std::size_t n)
        : vx(n), vy(n), vz(n), mass(n), x(n), y(n), z(n), id(n) {}
};

double kinetic_aos(const std::vector<ParticleAoS>& v) {
    double sum = 0.0;
    for (const auto& p : v)
        sum += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz);
    return sum;
}

double kinetic_soa(const ParticleSoA& v, std::size_t n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        sum += 0.5 * v.mass[i] * (v.vx[i] * v.vx[i] + v.vy[i] * v.vy[i] + v.vz[i] * v.vz[i]);
    return sum;
}

void demo() {
    std::cout << "=== Part 2. AoS vs SoA (데이터 지역성) ===\n";
    std::cout << "파티클 " << kN << "개, 운동에너지 합계 계산\n";

    std::vector<ParticleAoS> aos(kN);
    ParticleSoA soa(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        double d = static_cast<double>(i % 1000);
        aos[i] = {d, d, d, d * 0.1, d * 0.2, d * 0.3, d + 1.0, static_cast<std::int64_t>(i)};
        soa.x[i] = d;
        soa.y[i] = d;
        soa.z[i] = d;
        soa.vx[i] = d * 0.1;
        soa.vy[i] = d * 0.2;
        soa.vz[i] = d * 0.3;
        soa.mass[i] = d + 1.0;
        soa.id[i] = static_cast<std::int64_t>(i);
    }

    double r1 = 0.0, r2 = 0.0;
    double t_aos = util::median_ms([&] { r1 = kinetic_aos(aos); });
    double t_soa = util::median_ms([&] { r2 = kinetic_soa(soa, kN); });
    util::do_not_optimize(r1);
    util::do_not_optimize(r2);

    std::cout << "[최적화 전] AoS: " << t_aos << " ms (결과 " << r1 << ")\n";
    std::cout << "[최적화 후] SoA: " << t_soa << " ms (결과 " << r2 << ")\n";
    std::cout << "-> " << t_aos / t_soa << "배 빠름"
              << (r1 == r2 ? " (결과 일치)" : " (결과 불일치!)") << "\n\n";
}

}  // namespace part2

int main() {
    std::cout << "하드웨어 스레드 수: " << std::thread::hardware_concurrency() << "\n";
    std::cout << "L1 캐시 라인: " << 64 << "바이트 가정 (x86-64 표준)\n\n";
    part1::demo();
    part2::demo();
    return 0;
}
