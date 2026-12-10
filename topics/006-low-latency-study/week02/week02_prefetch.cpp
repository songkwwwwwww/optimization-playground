// week02_prefetch.cpp
//
// Week 2. 소프트웨어 프리페칭(Software Prefetching)
//   - Part 1: 링크드 리스트 포인터 체이싱 — 순수 순회 vs __builtin_prefetch (거리 튜닝 포함)
//   - Part 2: 이진 탐색 — 일반 버전 vs 자식 노드 양쪽 프리페치 버전
//   - Part 3: 행렬 전치 — naive vs 루프 타일링(블로킹)
//
// 컴파일: g++ -O2 -march=native -std=c++17 week02_prefetch.cpp -o week02
// 실행:   ./week02
//         (가능하면 taskset -c 0 ./week02 처럼 코어를 고정하고 실행)
//
// 요구사항: GCC 또는 Clang (__builtin_prefetch 지원)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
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

// 16바이트 노드: next 포인터를 따라가는 것 자체가 데이터 의존성 체인.
// 노드 순서를 무작위로 섞어 하드웨어 프리페처가 패턴을 잡지 못하게 한다.
struct Node {
    std::uint64_t val;
    Node* next;
};

struct List {
    std::vector<Node> pool;
    Node* head = nullptr;
    std::size_t n = 0;
};

List build_random_list(std::size_t n, std::uint32_t seed = 42) {
    List L;
    L.pool.resize(n);
    L.n = n;
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    for (std::size_t i = 0; i < n; ++i) {
        L.pool[i].val = static_cast<std::uint64_t>(i);  // 합 검증용: 총합은 n*(n-1)/2
        L.pool[i].next = nullptr;
    }
    for (std::size_t i = 0; i + 1 < n; ++i)
        L.pool[idx[i]].next = &L.pool[idx[i + 1]];
    L.head = &L.pool[idx[0]];
    return L;
}

// (A) 최적화 전: 순수 포인터 체이싱. 매 반복이 이전 next 로드에 의존한다.
std::uint64_t walk_plain(Node* head, std::size_t n) {
    std::uint64_t sum = 0;
    Node* p = head;
    for (std::size_t i = 0; i < n; ++i) {
        sum += p->val;
        p = p->next;
    }
    return sum;
}

// (B) 최적화 후: dist만큼 앞에 있는 노드를 미리 프리페치.
//     i번째 반복에서 q는 p보다 dist 앞에 있으므로, dist번 반복 뒤에 읽을 노드를
//     메모리 레이턴시만큼 일찍 요청해 둔다.
std::uint64_t walk_prefetch(Node* head, std::size_t n, std::size_t dist) {
    std::uint64_t sum = 0;
    Node* p = head;
    Node* q = head;
    for (std::size_t i = 0; i < dist; ++i) q = q->next;
    std::size_t i = 0;
    const std::size_t m = n - dist;
    for (; i < m; ++i) {
        __builtin_prefetch(q, 0, 3);  // 읽기용, 높은 시간적 지역성 힌트
        sum += p->val;
        p = p->next;
        q = q->next;
    }
    for (; i < n; ++i) {  // 꼬리: 프리페치 없이 마무리
        sum += p->val;
        p = p->next;
    }
    return sum;
}

void run() {
    constexpr std::size_t kNodes = 8'000'000;  // 128MB — LLC를 훌쩍 넘김
    std::puts("== Part 1a. 링크드 리스트 포인터 체이싱 (800만 노드, 무작위 순서) ==");
    std::puts("   의존성 체인: 매 로드가 이전 로드 결과에 의존 → OoO가 앞서 실행 불가");
    List L = build_random_list(kNodes);
    const std::uint64_t expected = kNodes * (kNodes - 1) / 2;

    // 거리 튜닝: 각 거리로 1회씩 측정해 가장 빠른 것을 선택
    const std::size_t candidates[] = {4, 8, 16, 32, 64};
    std::size_t best_dist = candidates[0];
    double best_t = 1e18;
    std::uint64_t sink = 0;
    walk_prefetch(L.head, kNodes, best_dist);  // warm-up
    for (std::size_t d : candidates) {
        double t0 = util::now_ms();
        sink = walk_prefetch(L.head, kNodes, d);
        double t = util::now_ms() - t0;
        util::do_not_optimize(sink);
        std::printf("  거리 %2zu: %8.1f ms\n", d, t);
        if (t < best_t) { best_t = t; best_dist = d; }
    }
    std::printf("  -> 선택된 프리페치 거리: %zu\n", best_dist);

    double t_plain = util::median_ms([&] {
        sink = walk_plain(L.head, kNodes);
        util::do_not_optimize(sink);
    });
    double t_pf = util::median_ms([&] {
        sink = walk_prefetch(L.head, kNodes, best_dist);
        util::do_not_optimize(sink);
    });

    std::uint64_t s1 = walk_plain(L.head, kNodes);
    std::uint64_t s2 = walk_prefetch(L.head, kNodes, best_dist);
    std::printf("  (A) 프리페치 없음 : %8.1f ms  (합=%llu, %s)\n", t_plain,
                (unsigned long long)s1, s1 == expected ? "검증 OK" : "검증 FAIL");
    std::printf("  (B) 프리페치 적용 : %8.1f ms  (합=%llu, %s)\n", t_pf,
                (unsigned long long)s2, s2 == expected ? "검증 OK" : "검증 FAIL");
    std::printf("  개선: %.2fx\n\n", t_plain / t_pf);
}

}  // namespace part1

namespace gather {

// 대조군: 서로 독립적인 랜덤 gather.
// 로드끼리 의존성이 없어 CPU의 OoO 엔진이 이미 여러 미스를 파이프라이닝한다.
constexpr std::size_t kTable = 1u << 25;  // 256MB
constexpr std::size_t kQ = 8'000'000;

void run() {
    std::puts("== Part 1b. 랜덤 gather (독립 로드 800만 회, 256MB 테이블) ==");
    std::puts("   독립 로드: OoO 엔진이 이미 앞서 실행 → SW 프리페치가 끼어들 틈이 적음");
    std::vector<std::uint64_t> table(kTable);
    for (std::size_t i = 0; i < kTable; ++i) table[i] = i * 2654435761ull;
    std::mt19937_64 rng(99);
    std::vector<std::uint32_t> idx(kQ);
    for (auto& x : idx) x = static_cast<std::uint32_t>(rng() % kTable);

    std::uint64_t sink = 0;
    double t_plain = util::median_ms([&] {
        std::uint64_t s = 0;
        for (std::size_t i = 0; i < kQ; ++i) s += table[idx[i]];
        sink = s;
        util::do_not_optimize(sink);
    });
    constexpr std::size_t kDist = 16;
    double t_pf = util::median_ms([&] {
        std::uint64_t s = 0;
        std::size_t i = 0;
        const std::size_t m = kQ - kDist;
        for (; i < m; ++i) {
            __builtin_prefetch(&table[idx[i + kDist]], 0, 3);
            s += table[idx[i]];
        }
        for (; i < kQ; ++i) s += table[idx[i]];
        sink = s;
        util::do_not_optimize(sink);
    });
    std::printf("  (A) 프리페치 없음 : %8.1f ms\n", t_plain);
    std::printf("  (B) 프리페치 적용 : %8.1f ms\n", t_pf);
    std::printf("  개선: %.2fx\n\n", t_plain / t_pf);
}

}  // namespace gather

namespace part2 {

constexpr std::size_t kSize = 1u << 25;  // 3,300만 키, 256MB — LLC를 훌쩍 넘김
constexpr std::size_t kQueries = 200'000;

// (A) 최적화 전: 교과서적 이진 탐색. 매 단계의 로드가 이전 비교 결과에 의존한다.
std::size_t bs_plain(const std::uint64_t* a, std::size_t n, std::uint64_t key) {
    std::size_t lo = 0, hi = n;
    while (lo < hi) {
        std::size_t mid = lo + (hi - lo) / 2;
        if (a[mid] < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// (B) 최적화 후: 다음 단계에서 읽을 두 후보(왼쪽 자식/오른쪽 자식)를 비교 전에
//     미리 프리페치. 어느 쪽으로 갈지 모르니 양쪽 다 요청한다.
std::size_t bs_prefetch(const std::uint64_t* a, std::size_t n, std::uint64_t key) {
    std::size_t lo = 0, hi = n;
    while (lo < hi) {
        std::size_t half = (hi - lo) / 2;
        std::size_t mid = lo + half;
        __builtin_prefetch(&a[lo + half / 2], 0, 3);   // 다음 단계 왼쪽 후보
        __builtin_prefetch(&a[mid + half / 2], 0, 3);  // 다음 단계 오른쪽 후보
        if (a[mid] < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

void run() {
    std::puts("== Part 2. 이진 탐색 (3,300만 정렬 키, 20만 무작위 쿼리) ==");
    std::vector<std::uint64_t> a(kSize);
    for (std::size_t i = 0; i < kSize; ++i) a[i] = i * 2 + 1;  // 홀수 정렬 배열

    std::mt19937_64 rng(1234);
    std::vector<std::uint64_t> qs(kQueries);
    for (auto& q : qs) q = rng() % (kSize * 2);

    std::uint64_t sink = 0;
    double t_plain = util::median_ms([&] {
        std::uint64_t acc = 0;
        for (auto q : qs) acc += bs_plain(a.data(), kSize, q);
        sink = acc;
        util::do_not_optimize(sink);
    });
    double t_pf = util::median_ms([&] {
        std::uint64_t acc = 0;
        for (auto q : qs) acc += bs_prefetch(a.data(), kSize, q);
        sink = acc;
        util::do_not_optimize(sink);
    });

    // 정확성 검증: 두 버전의 결과가 전부 일치해야 함
    bool ok = true;
    for (std::size_t i = 0; i < kQueries; i += 997) {
        if (bs_plain(a.data(), kSize, qs[i]) != bs_prefetch(a.data(), kSize, qs[i])) {
            ok = false;
            break;
        }
    }
    std::printf("  (A) 프리페치 없음 : %8.1f ms  (쿼리당 %.1f ns)\n", t_plain,
                t_plain * 1e6 / kQueries);
    std::printf("  (B) 프리페치 적용 : %8.1f ms  (쿼리당 %.1f ns)\n", t_pf,
                t_pf * 1e6 / kQueries);
    std::printf("  개선: %.2fx  (결과 일치: %s)\n\n", t_plain / t_pf, ok ? "OK" : "FAIL");
}

}  // namespace part2

namespace part3 {

constexpr int kN = 4096;       // 4096x4096 double = 128MB
constexpr int kTileGood = 64;  // 64x64x8B = 32KB — L1에 들어감
constexpr int kTileBad = 128;  // 128x128x8B = 128KB — L1을 넘김 (역효과 데모용)

// (A) 최적화 전: 행 우선 읽기 + 열 우선 쓰기 → 쓰기 쪽이 캐시 라인을 낭비
void transpose_naive(const double* A, double* B, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) B[j * n + i] = A[i * n + j];
}

// (B) 최적화 후: 타일 단위로 잘라 작업 집합을 L1 캐시 안에 가둠.
//     "프리페칭의 수동 버전": 하드웨어에 맡기지 않고 접근 순서를 직접 설계.
void transpose_tiled(const double* A, double* C, int n, int t) {
    for (int ii = 0; ii < n; ii += t)
        for (int jj = 0; jj < n; jj += t)
            for (int i = ii; i < ii + t; ++i)
                for (int j = jj; j < jj + t; ++j) C[j * n + i] = A[i * n + j];
}

void run() {
    std::puts("== Part 3. 행렬 전치 4096x4096 (naive vs 타일링: 타일 크기 비교) ==");
    std::vector<double> A(kN * kN), B(kN * kN), C(kN * kN), D(kN * kN);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (auto& x : A) x = dist(rng);

    double t_naive = util::median_ms([&] {
        transpose_naive(A.data(), B.data(), kN);
        util::do_not_optimize(B.data()[0]);
    });
    double t_good = util::median_ms([&] {
        transpose_tiled(A.data(), C.data(), kN, kTileGood);
        util::do_not_optimize(C.data()[0]);
    });
    double t_bad = util::median_ms([&] {
        transpose_tiled(A.data(), D.data(), kN, kTileBad);
        util::do_not_optimize(D.data()[0]);
    });

    bool ok = std::equal(B.begin(), B.end(), C.begin()) &&
              std::equal(B.begin(), B.end(), D.begin());
    std::printf("  (A) naive        : %8.1f ms\n", t_naive);
    std::printf("  (B) 타일 64 (32KB, L1 적합): %8.1f ms  → %.2fx\n", t_good, t_naive / t_good);
    std::printf("  (C) 타일 128 (128KB, L1 초과): %8.1f ms  → %.2fx\n", t_bad, t_naive / t_bad);
    std::printf("  (결과 일치: %s)\n\n", ok ? "OK" : "FAIL");
}

}  // namespace part3

int main() {
    std::puts("Week 2. 소프트웨어 프리페칭 — 실측 벤치마크\n");
    part1::run();
    gather::run();
    part2::run();
    part3::run();
    return 0;
}
